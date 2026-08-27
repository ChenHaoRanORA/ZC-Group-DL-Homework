# NER 评估指标：实体级精确率/召回率/F1（纯 Python 实现，不依赖 seqeval）
from __future__ import annotations


def bio_to_entities(labels: list[str]) -> set[tuple[str, int, int]]:
    """把 BIO 标签序列转成实体集合 {(类型, 起始位置, 结束位置)}，结束位置为开区间。

    严格匹配才算命中：实体的类型、起始、结束位置全部一致才算一个正确预测。
    """
    entities = set()
    cur_type, start = None, -1
    for i, lab in enumerate(labels):
        if lab == 'O':
            if cur_type is not None:
                entities.add((cur_type, start, i))
            cur_type, start = None, -1
        elif lab.startswith('B-'):
            if cur_type is not None:
                entities.add((cur_type, start, i))
            cur_type, start = lab[2:], i
        elif lab.startswith('I-'):
            if cur_type != lab[2:]:
                # 非法标注（如 I 直接开头或类型跳变），当作新的 B 处理
                if cur_type is not None:
                    entities.add((cur_type, start, i))
                cur_type, start = lab[2:], i
    if cur_type is not None:
        entities.add((cur_type, start, len(labels)))
    return entities


def entity_f1_report(true_sequences, pred_sequences) -> dict:
    """实体级评估，返回 {precision, recall, f1, per_type: {类型: {precision, recall, f1}}}。

    Args:
        true_sequences: 真实标签序列列表（每项是 BIO 标签字符串列表）。
        pred_sequences: 预测标签序列列表。
    """
    overall = {'tp': 0, 'fp': 0, 'fn': 0}
    type_totals = {}

    for true_labels, pred_labels in zip(true_sequences, pred_sequences):
        true_entities = bio_to_entities(true_labels)
        pred_entities = bio_to_entities(pred_labels)
        for ent_type in {e[0] for e in true_entities} | {e[0] for e in pred_entities}:
            te = {e for e in true_entities if e[0] == ent_type}
            pe = {e for e in pred_entities if e[0] == ent_type}
            totals = type_totals.setdefault(ent_type, {'tp': 0, 'fp': 0, 'fn': 0})
            totals['tp'] += len(te & pe)
            totals['fp'] += len(pe - te)
            totals['fn'] += len(te - pe)

    def _to_rates(totals):
        p = totals['tp'] / (totals['tp'] + totals['fp']) if totals['tp'] + totals['fp'] else 0.0
        r = totals['tp'] / (totals['tp'] + totals['fn']) if totals['tp'] + totals['fn'] else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        return {'precision': p, 'recall': r, 'f1': f1}

    per_type = {t: _to_rates(totals) for t, totals in sorted(type_totals.items())}
    for totals in type_totals.values():
        for key in ('tp', 'fp', 'fn'):
            overall[key] += totals[key]
    report = _to_rates(overall)
    report['per_type'] = per_type
    return report


def token_accuracy(true_sequences, pred_sequences) -> float:
    """token 级别准确率（每个字符的标注是否正确）。"""
    correct = total = 0
    for t, p in zip(true_sequences, pred_sequences):
        for a, b in zip(t, p):
            total += 1
            correct += int(a == b)
    return correct / total if total else 0.0
