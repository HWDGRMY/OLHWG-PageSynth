# OLHWG-PageSynth

## 项目简介

本项目是 ICLR 2025 论文 **《Decoupling Layout from Glyph in Online Chinese Handwriting Generation》** 的复现与工程化实现，基于 **CASIA-OLHWDB 在线手写数据集（1020 位书写者）**。

论文将整行中文手写生成拆成两层：

1. **布局生成器**：使用 LSTM 预测每个字符的边界框；
2. **字符合成器**：使用 1D U-Net + DDPM 在字符框内生成对应风格的轨迹。

本项目完成了：

1. **布局/单字复现**：完成单字生成、行布局生成与整页拼装流程；论文评测用的文本行识别器未公开，因此 AR/CR 无法复现（生成器代码与权重完整）。
2. **数据重建**：从 `.pot` 原始文件重建 1020 位作者的单字数据，并生成连续索引与原编号的映射。
3. **页面级风格**：从 `.wptt` 提取行距、行首缩进、行倾斜等页面级排版统计。
4. **批处理推理**：支持行内批处理、按作者并行、SQLite 任务状态和原子结果提交。

## 数据集

使用 CASIA-OLHWDB 的两个子集，二者由同一批 1020 位书写者产生：

| 用途 | 数据集 | 原始格式 | 本项目使用 |
|---|---|---|---|
| 单字风格 | CASIA-OLHWDB 1.0–1.2 | `.pot` | `datas_full.npy` |
| 页面级排版 | CASIA-OLHWDB 2.0–2.2 | `.wptt` | `page_stats.npy` |
| 行布局 | CASIA-OLHWDB 2.0–2.2 | `.npy` | `all_datas.npy` |

数据重建说明：HuggingFace 上的预处理版本 `datas.npy` 中，DB1.2 的 300 位作者数据不完整（每人约 260 字）。本项目使用官方 `.pot` 文件重建，1020 位作者每人 2460–4036 字。

数据集版权归中国科学院自动化研究所（NLPR）所有，请仅用于学术研究。

## 项目结构

```text
OLHWG-PageSynth/
├── configs/
│   ├── default.yaml                # 模型、数据与输出路径配置
│   ├── author_split.yaml           # 作者训练/测试页划分
│   └── author_split.yaml.bak       # 作者划分备份
├── data/
│   ├── metadata.csv                # 原始数据元信息
│   ├── raw/                        # 原始 .pot/.wptt 目录
│   │   └── .gitkeep                # 保留空目录
│   └── processed/
│       ├── .gitkeep                # 保留空目录
│       ├── datas.npy               # 原始单字数据（兼容旧流程）
│       ├── datas_full.npy          # 重建的 1020 位作者单字数据
│       ├── test_datas.npy          # 单字测试集
│       ├── writer_id_map.json      # 连续索引与原编号映射
│       ├── all_datas.npy           # 行级数据集
│       ├── dictionary.npy          # 行字典（3057 类）
│       ├── mydict.npy              # 单字字典（4055 类）
│       ├── char_boxes.npy          # 字符边界框先验
│       ├── char_lengths.npy        # 字符平均长度
│       ├── page_stats.npy          # 页面级排版统计
│       └── style_features/
│           └── *.pt                # 1020 位作者风格特征缓存
├── checkpoints/
│   ├── pretrained/
│   │   ├── .gitkeep                # 保留空目录
│   │   ├── unetddpm450000.pth      # DDPM 去噪网络权重
│   │   ├── style_encoder450000.pth # 风格编码器权重
│   │   └── boxlstm3000.pth         # 行布局 LSTM 权重
│   └── finetuned/
│       └── .gitkeep                # 保留空目录
├── src/
│   ├── models/
│   │   ├── __init__.py             # 模型包初始化
│   │   ├── basemodel.py            # 1D U-Net 基础模块
│   │   ├── unet_ddpm.py            # DDPM 训练/采样
│   │   ├── style_encoder.py        # 多尺度风格编码器
│   │   └── box_lstm.py             # 行布局 LSTM
│   ├── datasets/
│   │   ├── __init__.py             # 数据包初始化
│   │   ├── char_dataset.py         # 单字数据集
│   │   ├── load_pot.py             # .pot 解析
│   │   ├── load_wptt.py            # .wptt 解析
│   │   └── page_dataset.py         # 行级数据与字符框提取
│   ├── pipeline/
│   │   ├── __init__.py             # 流水线包初始化
│   │   ├── box_layout.py           # 条件/无条件布局
│   │   ├── task_store.py           # SQLite 批量任务状态
│   │   ├── page_generator.py       # 整页拼装
│   │   ├── line_assembler.py       # 单行拼装
│   │   ├── batch_worker.py         # 旧串行批处理
│   │   └── style_extractor.py      # 风格特征提取
│   ├── evaluation/
│   │   ├── __init__.py             # 评测包初始化
│   │   ├── char_metrics.py         # 单字内容/风格/DTW 指标
│   │   ├── dtw_metric.py           # 归一化 DTW
│   │   └── layout_metrics.py       # ∇1–∇8 布局指标
│   └── utils/
│       ├── __init__.py             # 工具包初始化
│       ├── data_utils.py           # 轨迹清洗、归一化
│       ├── draw_utils.py           # 轨迹/页面绘制
│       └── logger.py               # 日志配置
├── scripts/
│   ├── data/
│   │   ├── rebuild_datas.py        # 从 .pot 重建单字数据
│   │   ├── build_char_boxes.py     # 统计字符框先验
│   │   ├── build_char_lengths.py   # 统计字符平均长度
│   │   ├── build_page_stats.py     # 提取页面排版统计
│   │   └── prepare_data.py         # 缓存作者风格特征
│   ├── train/
│   │   └── train_layout.py         # 训练行布局 LSTM
│   ├── inference/
│   │   ├── infer_single_line.py    # 单行生成
│   │   ├── infer_single_page.py    # 单页生成
│   │   └── run_batch.py            # 并行批处理
│   └── evaluation/
│       ├── evaluate_layout.py      # 布局指标评测
│       └── compare_single_char.py  # 官方式单字对比
├── outputs/
│   ├── pages/
│   │   └── .gitkeep                # 保留空目录
│   └── fake_pages/
│       ├── .gitkeep                # 保留空目录
│       └── .tasks.sqlite           # 批量任务状态（运行时生成）
├── requirements.txt                # Python 依赖
├── .gitignore                      # Git 忽略规则
├── LICENSE                         # MIT 许可证
└── README.md                       # 项目说明
```

## 环境配置

```bash
pip install -r requirements.txt
```

PyTorch 可按本机 CUDA 版本安装：

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

## 数据准备

从 CASIA 官网下载 `.pot` / `.wptt` 文件，放入 `data/raw/`：

```text
data/raw/
├── Pot1.0Train/, Pot1.0Test_2/
├── Pot1.1Train_2/, Pot1.1Test_2/
├── Pot1.2Train_2/, Pot1.2Test/
├── WPTT2.0-Train/, WPTT2.0-Test/
├── WPTT2.1-Train/, WPTT2.1-Test/
└── WPTT2.2-Train/, WPTT2.2-Test/
```

从 HuggingFace 下载预训练权重到 `checkpoints/pretrained/`：

```bash
wget https://huggingface.co/datasets/Immortalman12/OLHWD/resolve/main/unetddpm450000.pth
wget https://huggingface.co/datasets/Immortalman12/OLHWD/resolve/main/style_encoder450000.pth
wget https://raw.githubusercontent.com/singularityrms/OLHWG/main/bonibox_gen/boxlstm3000.pth
```

也可以直接打开数据集页面：

<https://huggingface.co/datasets/Immortalman12/OLHWD/tree/main>

从 HuggingFace 下载辅助 `.npy` 到 `data/processed/`：

```bash
wget https://huggingface.co/datasets/Immortalman12/OLHWD/resolve/main/all_datas.npy
wget https://huggingface.co/datasets/Immortalman12/OLHWD/resolve/main/dictionary.npy
wget https://huggingface.co/datasets/Immortalman12/OLHWD/resolve/main/mydict.npy
wget https://huggingface.co/datasets/Immortalman12/OLHWD/resolve/main/test_datas.npy
```

执行数据预处理：

```bash
python scripts/data/rebuild_datas.py
python scripts/data/build_char_boxes.py
python scripts/data/build_char_lengths.py
python scripts/data/build_page_stats.py
python scripts/data/prepare_data.py --config configs/default.yaml
```

## 单页生成

```bash
python scripts/inference/infer_single_page.py \
    --config configs/default.yaml \
    --author_id 0
```

也可手动指定文本：

```bash
python scripts/inference/infer_single_page.py \
    --config configs/default.yaml \
    --author_id 0 \
    --text "床前明月光\n疑是地上霜\n举头望明月\n低头思故乡"
```

输出：

```text
outputs/pages/author_0000/generated_page.png
outputs/pages/author_0000/generated_page.npy
```

## 单行生成

```bash
python scripts/inference/infer_single_line.py \
    --author_id 70 \
    --text "孙子曰兵者国之大事"
```

单行生成同样使用 `BoxLstm` 布局；提供参考行时可使用条件布局：

```bash
python scripts/inference/infer_single_line.py \
    --author_id 70 \
    --text "孙子曰兵者国之大事" \
    --reference_index 70 \
    --reference_line 0
```

## 条件布局（In-Context）

默认使用无 prefix 布局，效果接近论文的 Unconditional。提供参考作者后，前 10 个字符使用参考行的真实框作为 prefix：

```bash
python scripts/inference/infer_single_page.py \
    --config configs/default.yaml \
    --author_id 70 \
    --reference_index 70 \
    --reference_line 0
```

说明：

- `--reference_index` 是 `data/processed/all_datas.npy` 中的作者索引，不是连续索引 0–1019；应选择同一作者的参考行。
- `--reference_line` 是该作者的行号，默认 0。
- 不传 `--reference_index` 时使用无 prefix 布局。
- 布局实现位于 `src/pipeline/box_layout.py`，采用官方 `conditional_generate_boxes` 的 prefix 构造方式。

## 批量生成

```bash
# 验证 2 位作者
python scripts/inference/run_batch.py \
    --n_workers 1 \
    --author_ids 0,1

# 全量 1020 位作者
python scripts/inference/run_batch.py --n_workers 2
```

主要参数：

- `--n_workers`：并行进程数；GPU 已饱和时增加无效，建议 1–2。
- `--author_ids`：逗号分隔的连续索引；不填则处理全部 1020 位。
- `--no_reference`：禁用参考行 prefix，回退无 prefix 布局。
- `--max_lines`：每位作者最多生成的行数；0 表示全部。
- `--resume`：默认 `True`，仅跳过可解析的完整结果；`False` 时强制重新生成。

批量任务使用 `outputs/fake_pages/.tasks.sqlite` 保存状态，并通过输出目录锁避免重复调度。结果先写临时文件，校验后原子替换为：

```text
outputs/fake_pages/author_XXXX.npy
outputs/fake_pages/author_XXXX.json
```

参考行会从 `all_datas.npy` 中按测试页行文本自动匹配；匹配不到时该作者回退无 prefix 布局。

## 布局指标评测

```bash
# 默认最后 200 位作者，作为代理测试集
python scripts/evaluation/evaluate_layout.py --config configs/default.yaml

# 快速验证
python scripts/evaluation/evaluate_layout.py \
    --n_writers 50 \
    --lines_per_writer 2 \
    --output eval_layout.json
```

输出包括：

- `unconditional.mean/std/median`：无 prefix 布局的 ∇1–∇8；
- `conditional_prefix.mean/std/median`：前 10 个真实框作 prefix 后的 ∇1–∇8；
- `paper_table3`：论文 Table 3 的参考值。

当前代理测试结果：

| 指标 | 无 prefix | 10 字 prefix | 论文 In-Context |
|---|---:|---:|---:|
| ∇1 | 0.044 | 0.043 | 0.046 |
| ∇2 | 0.125 | 0.085 | 0.122 |
| ∇3 | 0.058 | 0.056 | 0.062 |
| ∇4 | 0.060 | 0.057 | 0.058 |
| ∇5 | 0.131 | 0.093 | 0.129 |
| ∇6 | 0.134 | 0.097 | 0.129 |
| ∇7 | 0.381 | 0.378 | 0.364 |
| ∇8 | 0.403 | 0.391 | 0.419 |

8 项指标中有 7 项达到或优于论文 In-Context；∇7 相差 0.014。该结果来自代理测试集，不能据此宣称整体超过论文。

页面生成连通性测试：

```bash
python scripts/inference/infer_single_page.py \
    --author_id 70 \
    --text "孙子曰兵者国之大事死生之地" \
    --reference_index 70 \
    --output_dir _smoke_page
```

两条路径均可生成 `generated_page.png` 与 `generated_page.npy`；带 prefix 路径约 28.6 秒，无 prefix 路径约 29.6 秒。生成视觉质量由 DDPM 权重决定，布局模块仅负责框位置与行拼装。

## 踩坑记录

### 坑 1：`char_len` 使用全局中位数导致复杂字崩坏

- **现象**：简单字清晰，复杂字崩成乱线。
- **原因**：训练时每个字 label 长度是该字的真实长度（14–104 步），推理时统一使用全局中位数 57 步。
- **处理**：从 `datas_full.npy` 查询每个字的真实长度。

### 坑 2：`num_samples=3` 模糊风格特征

- **现象**：缓存 `.pt` 后生成质量低于现场提取。
- **原因**：官方 `get_style_batch_10` 仅采样 1 次，多次平均会模糊风格特征。
- **处理**：改为 `num_samples=1`。

### 坑 3：`L` 动态化导致位置编码异常

- **现象**：将 `L` 从 120 改小到 72 或 104 后整页崩溃。
- **原因**：模型训练时的时间步长在 100–120 附近，动态改小后位置编码落在分布外。
- **处理**：`L` 固定为 120。

### 坑 4：原始 `datas.npy` 中 300 位作者数据不完整

- **现象**：`datas.npy` 有 1020 个 slot，其中 300 个只有约 260 字。
- **原因**：HuggingFace 预处理版本中 DB1.2 的 300 位作者数据被截断。
- **处理**：从 `.pot` 重建完整的 `datas_full.npy`，并生成 `writer_id_map.json`。

### 坑 5：逐字推理 GPU 虚忙

- **现象**：GPU 利用率 90% 以上，但功耗仅约 50 W。
- **原因**：每次推理 `bs=1`，GPU 时间被 kernel launch 占据，算力利用率低。
- **处理**：改为一行内批处理（`bs = 该行字数`）。

### 坑 6：U-Net 下采样长度必须对齐

- **现象**：`RuntimeError: The size of tensor a (26) must match the size of tensor b (25)`。
- **原因**：1D U-Net 三层下采样（stride=2）要求输入长度是 8 的倍数。
- **处理**：`L = 120`（8 × 15）。

### 坑 7：行布局需要 In-Context 前缀

- **现象**：仅使用字符先验进行布局时，水平间距 ∇2/∇5/∇6 与论文 In-Context 存在差距。
- **处理**：
  - `src/pipeline/box_layout.py` 按官方 `conditional_generate_boxes()` 的方式构造 10 字 prefix；
  - `infer_single_page.py` 提供 `--reference_index/--reference_line`；
  - `run_batch.py` 从 `all_datas.npy` 自动匹配参考行，匹配不到时回退无 prefix。

### 坑 8：空标签导致真实框与预测框错位

- **现象**：`all_datas` 的 `tag` 中存在空字符串。`text = ''.join(tag)` 会使文本变短，而真实框提取未同步过滤空标签，导致后续字符框整体错位；∇7/∇8 为相邻字比值，错位会进一步放大误差。
- **处理**：
  - `evaluate_layout.py` 与 `infer_single_page.py` 的参考行解析均跳过空标签；
  - 校验 `len(real_boxes) == len(text)`，不满足则跳过该行；
  - 评测使用同一行成对比较，并输出 mean/median/std。

### 坑 9：AR/CR 的识别器缺失

- **现象**：论文 AR=0.852、CR=0.857，本地无法计算。
- **原因**：官方发布中缺少的是**评测用文本行识别器**，官方代码中仅有单字内容/风格分类器，`evaluate_line.py` 只生成测试行，官方 README 亦注明部分文件未提供。
- **处理**：README 与 `evaluate_layout.py` 仅报告布局 ∇1–∇8；AR/CR 保留为不可复现项。

## 已知限制

- **条件布局依赖参考行**：`--reference_index` 必须指向同一作者的 `all_datas` 行；未提供参考行时回退无 prefix 布局。
- **`evaluate_layout.py` 仅评估布局 ∇1–∇8**：可同时输出无 prefix 与 10 字 prefix 两组结果；AR/CR 仍需文本行识别器。
- **`evaluate_layout.py` 使用代理划分**：`all_datas.npy` 未提供官方行级 train/test 划分，默认取最后 200 位作者；不宜将其视为论文 200 位测试作者的严格复现。
- **批量任务依赖 SQLite 状态**：`outputs/fake_pages/.tasks.sqlite` 记录任务状态；如需完全重建，删除该文件和对应输出后再运行。

## 参考文献

```bibtex
@inproceedings{ren2025decoupling,
  title={Decoupling Layout from Glyph in Online Chinese Handwriting Generation},
  author={Minsi Ren and Yan-Ming Zhang and Yi Chen},
  booktitle={The Thirteenth International Conference on Learning Representations},
  year={2025},
  url={https://openreview.net/forum?id=DhHIw9Nbl1}
}
```

## 致谢

- **原论文**：Ren et al., ICLR 2025
- **原代码**：[singularityrms/OLHWG](https://github.com/singularityrms/OLHWG)
- **数据集**：中国科学院自动化研究所 CASIA-OLHWDB 手写数据库
- **预处理数据**：[HuggingFace: Immortalman12/OLHWD](https://huggingface.co/datasets/Immortalman12/OLHWD)

## 许可证

本项目采用 MIT 许可证。
