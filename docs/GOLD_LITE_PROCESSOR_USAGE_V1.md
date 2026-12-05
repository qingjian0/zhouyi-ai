# Gold-Lite CLI：一次性 AI 典籍整理器

## 输入

支持 UTF-8 纯文本（按空行切分段落）或 JSONL（每行至少含 `text`，可附带 id、work、source 和任意来源元数据）。

## 配置

在本地执行环境设置，不要提交密钥：

- `GOLD_LITE_API_KEY`（或 `OPENAI_API_KEY`）
- `GOLD_LITE_MODEL`
- 可选：`GOLD_LITE_BASE_URL`，默认 OpenAI 兼容接口 `https://api.openai.com/v1`

## 执行

```bash
GOLD_LITE_API_KEY=... GOLD_LITE_MODEL=... \
python -m prototype.gold_lite_processor \
  --input data/classics/laozi.txt \
  --work '道德经' \
  --source '来源 URL 或来源 ID' \
  --output-dir artifacts/gold-lite/laozi
```

输出：

- `gold_lite_records.jsonl`：原文、训练文本、来源元数据、备注和摘要。
- `training.txt`：可直接供普通无监督预训练读取的文本。

每个请求包含一个有界批次；每个批次只调用一次模型，不执行双审/仲裁。默认每批最多 12,000 个原文字符，可按记录边界切批。某批失败时命令失败，不生成成功完成报告；使用新输出目录重跑，避免覆盖已有成果。原文与训练文本分别保存，来源/许可状态不被推断或提升。该工具只做文本准备，不授予版权许可，也不声称完成版本学认证。
