# 微博情感分类预测脚本
#
# 加载训练好的 TextCNN 模型（outputs/weibo-senti_best_model.pt），
# 对输入的一句话做情感分类，输出 positive / negative 及对应概率。
#
# 用法：
#   python src/scripts/predict_weibo.py --text "今天天气真不错，心情很好"
#   python src/scripts/predict_weibo.py --text "气死我了" --checkpoint outputs/weibo-senti_best_model.pt
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 保证脚本在任意 CWD 下都能导入 src 包
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import jieba
import torch

from src.models import TextCNN
from src.utils import get_device, load_checkpoint

DEFAULT_CHECKPOINT = REPO_ROOT / 'outputs' / 'weibo-senti_best_model.pt'


def predict_sentiment(text: str, checkpoint=DEFAULT_CHECKPOINT) -> dict:
    """对单句文本做情感分类，返回 {label, probs, tokens}。"""
    cfg, vocab, state_dict = load_checkpoint(checkpoint)
    device = get_device(cfg.device)

    model = TextCNN(
        vocab_size=len(vocab),
        embed_dim=cfg.embed_dim,
        num_filters=cfg.num_filters,
        filter_sizes=cfg.filter_sizes,
        num_classes=2,
        dropout=cfg.dropout,
        padding_idx=vocab.pad_id,
    )
    model.load_state_dict(state_dict)
    model.to(device).eval()

    # 与训练一致：jieba 分词 → 词表映射 → 截断到 max_len
    tokens = jieba.lcut(str(text))[:cfg.max_len]
    ids = [vocab[t] for t in tokens]
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)

    with torch.no_grad():
        logits = model(input_ids)
        probs = torch.softmax(logits, dim=1)[0].tolist()

    label = 'positive' if logits.argmax(dim=1).item() == 1 else 'negative'
    return {
        'text': text,
        'tokens': tokens,
        'label': label,
        'negative_prob': probs[0],
        'positive_prob': probs[1],
    }


def main():
    parser = argparse.ArgumentParser(description='微博情感分类预测')
    parser.add_argument('--text', type=str, required=True, help='待分类的一句话')
    parser.add_argument('--checkpoint', type=str, default=None, help='模型文件路径')
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint) if args.checkpoint else DEFAULT_CHECKPOINT
    result = predict_sentiment(args.text, checkpoint)

    print(f'输入：{result["text"]}')
    print(f'情感：{result["label"]}')
    print(f'概率：negative={result["negative_prob"]:.4f}, '
          f'positive={result["positive_prob"]:.4f}')


if __name__ == '__main__':
    main()
