"""Partition the existing serial canal model into exactly TWO balanced subsystems.

Inspired by the balanced graph-partitioning principle of Ocampo-Martinez,
Bovo & Puig (2011), DOI:10.1016/j.jprocont.2010.12.005.
This is a canal-specific adaptation, NOT a reproduction of that paper's full
algorithm. Each canal is a graph vertex. A feasible partition is two nonempty
contiguous blocks: every such partition cuts exactly one graph edge. Balance
is measured by local gate-discharge decision variables, not measured CPU time.
No MPC, ADMM, or hydrodynamic simulation is launched.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from openpyxl import load_workbook

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / 'data/MPC_C1/flexible_admm_config.json'
DEFAULT_OUTPUT = PROJECT_ROOT / 'data/load_balanced_partition'


@dataclass(frozen=True)
class Canal:
    identifier: str
    upstream: str
    downstream: str


def is_inside_project(path: Path) -> bool:
    """Python 3.8-compatible resolved-path containment check."""
    try:
        path.resolve().relative_to(PROJECT_ROOT.resolve())
    except ValueError:
        return False
    return True


def within_project(path: Path) -> Path:
    path = path.resolve()
    if not is_inside_project(path):
        raise ValueError(f'Path must remain inside the project: {path}')
    return path


def read_model(path: Path) -> tuple[list[Canal], dict[str, str]]:
    """Use the same worksheet columns as Util/ProjectUtil.py:readParafile."""
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        gate_rows = [row for row in book['gate_para'].iter_rows(min_row=2, values_only=True)
                     if row[0] is not None]
        names = {str(row[1]): str(row[0]) for row in gate_rows}
        gate_names = {str(row[0]): str(row[1]) for row in gate_rows}
        if len(names) != len(gate_rows) or len(gate_names) != len(gate_rows):
            raise ValueError('Duplicate gate name or ID in gate_para.')
        canals = []
        for row in book['canal_para'].iter_rows(min_row=2, values_only=True):
            if row[0] is not None:
                canals.append(Canal(str(row[0]), names[str(row[1])], names[str(row[2])]))
    finally:
        book.close()
    validate_chain(canals)
    return canals, gate_names


def validate_chain(canals: list[Canal]) -> None:
    if len(canals) < 2:
        raise ValueError('At least two canal reaches are needed.')
    if len({c.identifier for c in canals}) != len(canals):
        raise ValueError('Duplicate canal IDs.')
    gates = [canals[0].upstream] + [c.downstream for c in canals]
    if len(set(gates)) != len(gates):
        raise ValueError('Only a serial non-cyclic canal is supported.')
    for left, right in zip(canals, canals[1:]):
        if left.downstream != right.upstream:
            raise ValueError('canal_para must be ordered as one connected serial canal.')


def control_count(config: dict) -> int:
    horizon = config.get('mpc', {}).get('prediction_horizon_minutes')
    if horizon is None:
        start = datetime.fromisoformat(config['begin_time'])
        end = datetime.fromisoformat(config['end_time'])
        horizon = (end - start).total_seconds() / 60
    model = float(config['time_step_minutes'])
    control = float(config['control_step_minutes'])
    if min(float(horizon), model, control) <= 0:
        raise ValueError('Time steps and prediction horizon must be positive.')
    steps = float(horizon) / model
    ratio = control / model
    if not steps.is_integer() or not ratio.is_integer():
        raise ValueError('Horizon and control interval must be multiples of model step.')
    # Mirrors FlexibleDADMMControlTest.py control_steps, including instant zero.
    return len(range(0, int(steps), int(ratio)))


def evaluate_cut(canals: list[Canal], cut: int, fixed: set[str], nc: int) -> dict:
    """Count local decision copies exactly as _is_fixed_copy for a serial chain.

    A shared fixed gate has one prescribed copy in its downstream owner; the
    upstream local copy remains a decision variable in the current controller.
    Shared nonfixed gates have one decision sequence in EACH subsystem.
    """
    validate_chain(canals)
    if not 0 < cut < len(canals) or nc < 1:
        raise ValueError('Invalid cut or control count.')
    groups = [canals[:cut], canals[cut:]]
    local_gates = [[group[0].upstream] + [c.downstream for c in group] for group in groups]
    all_gates = set(sum(local_gates, []))
    if not fixed <= all_gates:
        raise ValueError(f'Unknown fixed gates: {sorted(fixed - all_gates)}')
    owners = {g: max(i for i, gates in enumerate(local_gates) if g in gates) for g in fixed}
    details = []
    for i, (group, gates) in enumerate(zip(groups, local_gates)):
        prescribed = [g for g in gates if g in fixed and owners[g] == i]
        decision = [g for g in gates if g not in prescribed]
        details.append({
            'name': f'subsystem_{i}', 'canals': [c.identifier for c in group],
            'model_reach_count': len(group), 'gates': gates,
            'decision_gates': decision, 'prescribed_gate_copies': prescribed,
            'gate_discharge_sequence_count': len(decision),
            'control_variable_count': len(decision) * nc,
        })
    counts = [d['control_variable_count'] for d in details]
    return {
        'cut_after_model_reach': cut, 'boundary_gate': canals[cut - 1].downstream,
        'cut_edge_count': 1, 'subsystems': details,
        'max_control_variable_count': max(counts),
        'absolute_load_difference': abs(counts[0] - counts[1]),
        'relative_load_difference': abs(counts[0] - counts[1]) / (sum(counts) / 2),
        'total_local_control_variables': sum(counts),
        # Integer equivalent of 2 * sum((n_i - mean(n))**2).
        'balance_score': (counts[0] - counts[1]) ** 2,
    }


def select_partition(canals: list[Canal], fixed: set[str], nc: int) -> tuple[dict, list[dict]]:
    candidates = [evaluate_cut(canals, cut, fixed, nc) for cut in range(1, len(canals))]
    # Bottleneck load first, then imbalance, then upstream-most cut for reproducibility.
    key = lambda c: (c['max_control_variable_count'], c['balance_score'], c['cut_after_model_reach'])
    return min(candidates, key=key), candidates


def collect_objective_weights(config: dict, canals: list[Canal]) -> dict:
    weights = {}
    for group in config['subsystems']:
        for identifier in group['canals']:
            if identifier in weights:
                raise ValueError('Overlapping source canal memberships are not supported.')
            weights[identifier] = group.get('objective_weights', {}).get(identifier, 1.0)
    if set(weights) != {c.identifier for c in canals}:
        raise ValueError('Source config must cover every model canal exactly once.')
    return weights


def csv_write(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def json_write(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description='Exactly two contiguous subsystems balanced by control variables.')
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--data-directory', type=Path,
                        help='Local directory containing the model and input files; overrides obsolete paths.')
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--paper-first-canal', default='JZZ49-JZZ50',
                        help='For display only; earlier model reaches are retained, not removed.')
    args = parser.parse_args()
    source = within_project(args.config)
    output = within_project(args.output_dir)
    config = json.loads(source.read_text(encoding='utf-8-sig'))
    notices = []
    if args.data_directory:
        data_dir = within_project(args.data_directory)
    else:
        configured = Path(config.get('data_directory', '.'))
        if not configured.is_absolute():
            configured = source.parent / configured
        configured = configured.resolve()
        required = [config['parameter_file'], config['input_file']]
        if (is_inside_project(configured)
                and all((configured / name).is_file() for name in required)):
            data_dir = configured
        elif all((source.parent / name).is_file() for name in required):
            data_dir = source.parent
            notices.append('The obsolete data_directory was replaced by the config directory in the NEW output config only.')
        else:
            raise ValueError('Cannot locate inputs inside the project; supply --data-directory.')
    model_file = within_project(data_dir / config['parameter_file'])
    input_file = within_project(data_dir / config['input_file'])
    if not model_file.is_file() or not input_file.is_file():
        raise FileNotFoundError('Model parameter file or control input file is missing.')
    scenario_name = config.get('mpc', {}).get('hydrodynamic', {}).get('scenario_input_file')
    if scenario_name and not within_project(data_dir / scenario_name).is_file():
        raise FileNotFoundError(f'Missing hydrodynamic scenario input: {scenario_name}')
    if config.get('backward_transfer', {}).get('source_by_gate'):
        raise ValueError('Nonempty source_by_gate must be remapped manually for a new partition.')
    canals, gate_names = read_model(model_file)
    weights = collect_objective_weights(config, canals)
    fixed = set(config.get('fixed_gates', []))
    nc = control_count(config)
    chosen, candidates = select_partition(canals, fixed, nc)
    ids = [c.identifier for c in canals]
    if args.paper_first_canal not in ids:
        raise ValueError('--paper-first-canal was not found in the model.')
    first_paper = ids.index(args.paper_first_canal)
    numbering = {c.identifier: (i - first_paper + 1 if i >= first_paper else None)
                 for i, c in enumerate(canals)}
    output_config = copy.deepcopy(config)
    output_config['data_directory'] = str(data_dir).replace('\\', '/')
    output_config['subsystems'] = [
        {'name': group['name'], 'canals': group['canals'],
         'objective_weights': {identifier: weights[identifier] for identifier in group['canals']}}
        for group in chosen['subsystems']]
    # No other controller parameters are changed.
    reference_config = copy.deepcopy(config)
    reference_config['data_directory'] = output_config['data_directory']
    reference_config['subsystems'] = output_config['subsystems']
    assert output_config == reference_config
    source_hashes = {str(p): sha256(p) for p in [source, model_file, input_file]}
    for group in chosen['subsystems']:
        group['paper_pool_numbers'] = [numbering[c] for c in group['canals'] if numbering[c] is not None]
    score = (chosen['max_control_variable_count'], chosen['balance_score'])
    tied = [c['boundary_gate'] for c in candidates
            if (c['max_control_variable_count'], c['balance_score']) == score]
    report = {
        'method': 'Two-way contiguous graph partition balanced by local control-variable count',
        'reference': {'authors': 'C. Ocampo-Martinez, S. Bovo, V. Puig', 'year': 2011,
                      'title': 'Partitioning approach oriented to the decentralised predictive control of large-scale systems',
                      'doi': '10.1016/j.jprocont.2010.12.005'},
        'adaptation': 'Weighted serial-canal adaptation of balanced graph partitioning; not a full reproduction of the cited algorithm.',
        'objective': ['minimize maximum local control-variable count',
                      'minimize squared difference of the two counts',
                      'choose upstream-most cut if still tied'],
        'graph_cut_note': 'Every feasible two-way contiguous partition cuts exactly one edge; no candidate has a cut-count advantage.',
        'load_definition': 'n_u,m = N_c * number of local gate-discharge sequences represented by decision variables',
        'scope': 'Counts only gate-discharge decision variables, not CVXPY auxiliary variables, constraints or measured CPU time.',
        'shared_gate_note': 'Shared nonfixed gate sequences are counted separately in both local problems, as in the controller.',
        'source_config': str(source), 'data_directory': str(data_dir),
        'source_sha256': source_hashes, 'generated_utc': datetime.now(timezone.utc).isoformat(),
        'number_of_subsystems': 2, 'number_of_model_reaches': len(canals),
        'number_of_control_instants': nc, 'fixed_gates': sorted(fixed),
        'paper_first_canal': args.paper_first_canal,
        'paper_numbering_note': 'Display mapping follows the manuscript plot range; all preceding model reaches remain in the optimization.',
        'number_of_candidate_partitions': len(candidates), 'optimal_boundary_ties': tied,
        'selected': chosen, 'notices': notices,
        'validation': {'coverage_exactly_once': True, 'contiguous': True,
                       'source_controller_parameters_preserved': True,
                       'simulation_executed': False},
    }
    output.mkdir(parents=True, exist_ok=True)
    if source == (output / 'flexible_admm_config_two_subsystems.json').resolve():
        raise ValueError('Output must not overwrite the source config.')
    json_write(output / 'partition_result.json', report)
    json_write(output / 'flexible_admm_config_two_subsystems.json', output_config)
    candidate_rows = []
    for candidate in candidates:
        candidate_rows.append({
            'boundary_gate': candidate['boundary_gate'],
            'cut_after_model_reach': candidate['cut_after_model_reach'],
            'upstream_control_variables': candidate['subsystems'][0]['control_variable_count'],
            'downstream_control_variables': candidate['subsystems'][1]['control_variable_count'],
            'maximum_control_variables': candidate['max_control_variable_count'],
            'absolute_difference': candidate['absolute_load_difference'],
            'relative_difference': candidate['relative_load_difference'],
            'cut_edge_count': 1, 'selected': candidate['boundary_gate'] == chosen['boundary_gate'],
            'optimal_tie': candidate['boundary_gate'] in tied})
    csv_write(output / 'candidate_partitions.csv', list(candidate_rows[0]), candidate_rows)
    assignment = []
    for group in chosen['subsystems']:
        for identifier in group['canals']:
            c = canals[ids.index(identifier)]
            assignment.append({'subsystem': group['name'], 'model_reach_index': ids.index(identifier)+1,
                               'canal_id': identifier, 'paper_pool': numbering[identifier] or '',
                               'upstream_gate': c.upstream, 'downstream_gate': c.downstream,
                               'objective_weight': weights[identifier]})
    csv_write(output / 'canal_assignment.csv', list(assignment[0]), assignment)
    lines = [
        '两子系统规模均衡划分结果',
        '========================',
        '参考：Ocampo-Martinez et al. (2011), DOI: 10.1016/j.jprocont.2010.12.005',
        '实现：将规模均衡图划分思路适配到连续串联渠道；不是完整复现原文算法。',
        '仅划分两个非空、连续、互不重叠的子系统；全部模型渠段均被保留。',
        f'源配置：{source}', f'模型渠段数：{len(canals)}；每个闸门流量序列控制时刻数：{nc}',
        f'候选边界数：{len(candidates)}；选定边界：{chosen["boundary_gate"]}（{gate_names[chosen["boundary_gate"]]}）',
        '目标：先最小化最大局部控制变量数，再最小化两个局部规模差；并列时选靠上游边界。',
        '每个候选方案都只切断一条连接，因此本例的边数目标相同。',
        '注意：控制变量数是计算负荷的规模代理，不等于实测求解时间；不统计辅助变量和约束。', '',
    ]
    for group in chosen['subsystems']:
        lines.extend([f'{group["name"]}:', f'  模型渠段：{", ".join(group["canals"])}',
                      f'  正文渠池编号：{group["paper_pool_numbers"]}',
                      f'  参与优化的闸门：{", ".join(group["decision_gates"])}',
                      f'  流量序列数：{group["gate_discharge_sequence_count"]}；控制变量数：{group["control_variable_count"]}', ''])
    lines.extend([f'局部控制变量数之差：{chosen["absolute_load_difference"]}',
                  f'最优并列边界：{", ".join(tied)}',
                  '正文12个渠池的映射起点为JZZ49-JZZ50；此前的JZZ48-JZZ49仍纳入第一个子系统。',
                  '输出配置继承源配置的控制器设置，仅替换subsystems及本机data_directory。',
                  '未运行MPC、ADMM或水动力模型，也未修改原配置。'] + notices)
    (output / 'partition_summary.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8-sig')
    assert all(sha256(Path(path)) == digest for path, digest in source_hashes.items()), 'Source file changed.'
    print('\n'.join(lines))
    print(f'Output directory: {output}')


if __name__ == '__main__':
    main()
