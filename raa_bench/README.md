# 评测与结果重算

## 离线验证

在仓库根目录运行以下命令。两条命令只用 Python 标准库。

```bash
python3 raa_bench/scripts/validate_open_source_data.py
python3 raa_bench/scripts/reproduce_results.py
```

第一条检查 432 条输入的四音色覆盖、音频哈希和打断标注。第二条读取 [paper_results](paper_results) 中的逐条判分，重算 GCM-Bench 主表、消融、人评和 FDB v1 指标及配对区间。

## 在线运行 GCM-Bench

在线实验使用 Python 3.11 或以上。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r raa_bench/requirements.txt
cp raa_bench/.env.example raa_bench/.env
```

在 `raa_bench/.env` 中配置以下服务。先用一对样本检查链路。

- 实时语音使用 `DASHSCOPE_API_KEY`。
- 文件转写使用 `qwen3-asr-flash-filetrans`。安装 [ossutil](https://help.aliyun.com/zh/oss/developer-reference/install-ossutil)，配置对临时目录的写入、签名和删除权限，并在 `ASR_OSS_URI` 填写 `oss://桶名/目录`。如转写服务使用独立密钥，填写 `ASR_API_KEY`。通过兼容的异步转写入口调用时，再设置 `ASR_API_BASE_URL`。
- 评分默认使用 `gpt-6.2-sol`，需要填写能够调用该模型的 `OPENAI_BASE_URL` 与 `OPENAI_API_KEY`。

```bash
python raa_bench/scripts/run_gcm.py --sample raa_A_003
```

完整命令如下。每个面板按其论文分组运行，每个条件使用相同的输入清单。

```bash
python raa_bench/scripts/run_gcm.py --panel main
python raa_bench/scripts/run_gcm.py --panel window
python raa_bench/scripts/run_gcm.py --panel prompt
python raa_bench/scripts/run_gcm.py --panel component
python raa_bench/scripts/reproduce_results.py --gcm-run-dir raa_bench/out/gcm
```

主实验每组 432 条输入，三个消融面板每组各 144 条。脚本依次进行流式推理、词级转写和评分，结果写入 `raa_bench/out/gcm/<panel>/<condition>/raa/<sample_id>/`。其中 `output.wav` 是时间对齐的助手录音，`output.json` 是转写，`raa_rating.json` 是按论文口径得到的逐条评分。各组目录下的 `samples.json` 记录实际处理的样本 ID。

`--dry-run` 可以在不调用服务时检查任务分配。重新生成整组录音时，使用新的 `--output-dir`。评估器按用户打断的起点截取已播放前缀，按结束点截取助手新回复。Judge 分别判断指代对象和操作。

## 在线运行 Full-Duplex-Bench v1

从 [FDB 官方数据说明](https://github.com/DanielLin94144/Full-Duplex-Bench/blob/main/v1_v1.5/dataset/README.md) 获取 v1.0 的 `synthetic_user_interruption` 目录，并准备 [FDB 官方项目](https://github.com/DanielLin94144/Full-Duplex-Bench)中的 `v1_v1.5/evaluation/eval_user_interruption.py`。仓库内的输入清单固定了 200 条官方输入的 SHA-256 和打断时间配置。

```bash
python raa_bench/scripts/run_fdb_v1.py --check-inputs \
  --dataset-dir /path/to/v1_0/synthetic_user_interruption

python raa_bench/scripts/run_fdb_v1.py \
  --dataset-dir /path/to/v1_0/synthetic_user_interruption \
  --upstream-evaluator /path/to/Full-Duplex-Bench/v1_v1.5/evaluation/eval_user_interruption.py
```

默认运行完整的 200 对输入。用 `--sample` 指定 Case ID 可以先验收单对输入。输出包含时间对齐的助手录音、打断结束后的回复片段、逐条分数和 `summary.json`。质量与首词时延只统计有效回复。首词时延以 FDB 标注的打断结束点为起点。

## 数据格式与来源

- [GCM-Bench 输入格式](data/README.md)
- [音频生成与封存说明](data/BUILD.md)
- [论文逐条结果与字段](paper_results/README.md)
