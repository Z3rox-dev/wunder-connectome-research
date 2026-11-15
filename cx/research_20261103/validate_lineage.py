#!/usr/bin/env python3
"""Fail-closed audit of declared training/selection ancestry for a held-out fold.

Usage: python validate_lineage.py lineage.json
       python validate_lineage.py --self-test

Partition names must be mutually disjoint sequence sets defined in the manifest.
Include EVERY label-dependent operation (weights, decoder tables, preprocessing,
calibration, distillation, checkpoint/ensemble selection) as a parent node.
This checks declarations, not their truth: it cannot recover missing history from
the existing checkpoints, which do not save training arguments/teacher hashes.
Per-row OOF does not imply exclusion of an outer evaluation fold from ancestors.
"""
import argparse
import json
from pathlib import Path


def validate(manifest):
    issues = []
    nodes = manifest.get('nodes', {})
    root = manifest.get('prediction_node')
    forbidden = set(manifest.get('evaluation_partitions', []))
    definitions = manifest.get('partitions', {})
    if not forbidden or any(p not in definitions for p in forbidden):
        issues.append('Evaluation partitions missing or undefined')
    if not root:
        return issues + ['prediction_node missing']
    if manifest.get('partitions_disjoint_verified') is not True:
        issues.append('Disjoint sequence partitions have not been verified')
    checked, visiting = set(), set()

    def visit(name, chain):
        path = ' -> '.join(chain + [name])
        if name in visiting:
            issues.append(f'{path}: cyclic ancestry')
            return
        if name in checked:
            return
        node = nodes.get(name)
        if not isinstance(node, dict):
            issues.append(f'{path}: missing provenance')
            return
        visiting.add(name)
        if node.get('history_complete') is not True:
            issues.append(f'{path}: incomplete history')
        for field in ('fit_label_partitions', 'selection_label_partitions'):
            used = node.get(field)
            if not isinstance(used, list):
                issues.append(f'{path}: {field} missing')
                continue
            unknown = set(used) - definitions.keys()
            if unknown:
                issues.append(f'{path}: undefined partitions {sorted(unknown)}')
            overlap = set(used) & forbidden
            if overlap:
                issues.append(f'{path}: {field} uses evaluation labels {sorted(overlap)}')
        parents = node.get('parents')
        if not isinstance(parents, list):
            issues.append(f'{path}: parent list missing')
        else:
            for parent in parents:
                visit(parent, chain + [name])
        if name == root and node.get('causal_inference_verified') is not True:
            issues.append(f'{path}: causal streaming inference not verified')
        visiting.remove(name)
        checked.add(name)

    visit(root, [])
    return issues


def self_test():
    import copy

    def node(fit=(), parents=(), selection=()):
        return {'history_complete': True, 'fit_label_partitions': list(fit),
                'selection_label_partitions': list(selection), 'parents': list(parents),
                'causal_inference_verified': True}

    clean = {'prediction_node': 'student', 'evaluation_partitions': ['V2'],
             'partitions_disjoint_verified': True,
             'partitions': {'Train': 'training sequence set', 'V1': 'selection set', 'V2': 'outer holdout'},
             'nodes': {'student': node(['Train', 'V1'], ['teacher'], ['V1']),
                       'teacher': node(['Train'])}}
    assert validate(clean) == []
    direct = copy.deepcopy(clean)
    direct['nodes']['student']['fit_label_partitions'].append('V2')
    assert any('evaluation labels' in issue for issue in validate(direct))
    nested = copy.deepcopy(clean)
    # A teacher trained on V2 produces OOF pseudo-labels for V1. The student
    # does not directly see V2 labels, but V2 has entered its ancestry.
    nested['nodes']['teacher']['fit_label_partitions'].append('V2')
    assert any('student -> teacher' in issue for issue in validate(nested))
    tuned = copy.deepcopy(clean)
    tuned['nodes']['student']['selection_label_partitions'] = ['V2']
    assert any('selection_label' in issue for issue in validate(tuned))
    missing = copy.deepcopy(clean)
    del missing['nodes']['teacher']
    assert any('missing provenance' in issue for issue in validate(missing))
    cyclic = copy.deepcopy(clean)
    cyclic['nodes']['teacher']['parents'] = ['student']
    assert any('cyclic' in issue for issue in validate(cyclic))
    lookahead = copy.deepcopy(clean)
    lookahead['nodes']['student']['causal_inference_verified'] = False
    assert any('causal' in issue for issue in validate(lookahead))
    incomplete = copy.deepcopy(clean)
    incomplete['nodes']['teacher']['history_complete'] = False
    assert any('incomplete' in issue for issue in validate(incomplete))
    return {'checks_passed': 8, 'coverage': ['clean ancestry', 'direct leakage', 'nested teacher leakage',
            'holdout tuning', 'missing parent', 'cycle', 'lookahead prediction', 'unknown history']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', nargs='?', type=Path)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test(), indent=2))
    elif args.manifest:
        problems = validate(json.loads(args.manifest.read_text()))
        print(json.dumps({'passed': not problems, 'issues': problems,
                          'limitation': 'Checks declared ancestry; does not certify declarations'}, indent=2))
        raise SystemExit(2 if problems else 0)
    else:
        parser.error('provide a manifest or --self-test')
