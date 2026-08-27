# MSRA 命名实体识别预测脚本
#
# 加载训练好的 BiLSTM-CRF 模型（outputs/msra-ner_best_model.pt），
# 对输入的一句话做实体提取，输出 PER（人名）/ ORG（机构）/ LOC（地名）实体及起止位置。
#
# 用法：
#   python src/scripts/predict_ner.py --text "我在北京上班，公司是腾讯"
#   python src/scripts/predict_ner.py --text "李明毕业于清华大学" --checkpoint outputs/msra-ner_best_model.pt
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 保证脚本在任意 CWD 下都能导入 src 包
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from src.metrics import bio_to_entities
from src.models import BiLSTMCRF
from src.utils import get_device, load_checkpoint

DEFAULT_CHECKPOINT = REPO_ROOT / 'outputs' / 'msra-ner_best_model.pt'

# 标签英文缩写 → 中文名，仅用于展示
TYPE_NAMES = {'PER': '人名', 'ORG': '机构', 'LOC': '地名'}


def predict_ner(text: str, checkpoint=DEFAULT_CHECKPOINT) -> dict:
    """对单句文本做命名实体识别，返回 {tags, entities}。

    entities 中每一项为 {type, name, start, end}，start/end 为字符级区间（左闭右开）。
    """
    cfg, vocab, state_dict = load_checkpoint(checkpoint)
    token2id, label2id = vocab['token2id'], vocab['label2id']
    id2label = {i: lab for lab, i in label2id.items()}
    device = get_device(cfg.device)

    model = BiLSTMCRF(
        vocab_size=len(token2id),
        embed_dim=cfg.embed_dim,
        hidden_dim=cfg.hidden_dim,
        num_tags=len(label2id),
        num_layers=cfg.num_layers,
        dropout=cfg.dropout,
        padding_idx=token2id['<pad>'],
    )
    model.load_state_dict(state_dict)
    model.to(device).eval()

    # 与训练一致：按字符切分 → 词表映射 → 截断到 max_len
    chars = list(str(text))
    if cfg.max_len is not None:
        chars = chars[:cfg.max_len]
    ids = [token2id.get(c, token2id['<unk>']) for c in chars]
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    mask = torch.ones_like(input_ids)

    with torch.no_grad():
        pred_ids = model(input_ids, mask)[0].tolist()
    tags = [id2label[i] for i in pred_ids]

    entities = []
    for ent_type, start, end in sorted(bio_to_entities(tags)):
        entities.append({
            'type': ent_type,
            'name': ''.join(chars[start:end]),
            'start': start,
            'end': end,
        })
    return {'text': text, 'tags': tags, 'entities': entities}


def main():
    parser = argparse.ArgumentParser(description='MSRA 命名实体识别预测')
    parser.add_argument('--text', type=str, required=True, help='待识别的一句话')
    parser.add_argument('--checkpoint', type=str, default=None, help='模型文件路径')
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint) if args.checkpoint else DEFAULT_CHECKPOINT
    result = predict_ner(args.text, checkpoint)

    print(f'输入：{result["text"]}')
    if not result['entities']:
        print('实体：未识别到实体')
        return
    print('实体：')
    for ent in result['entities']:
        print(f'  {ent["type"]}（{TYPE_NAMES.get(ent["type"], ent["type"])}）: '
              f'{ent["name"]}  [{ent["start"]}:{ent["end"]}]')


if __name__ == '__main__':
    main()
