# GB2599053A：内存数据重排参考模型

这篇专利做的是专用的 **Memory Manipulation Module（MMM）**：接管 CPU 原本要做的张量搬运、转置和布局转换。数据值基本不变，改变的是它们在内存里的位置。

- 标题：*Manipulation of data in a memory*。
- 申请人：Imagination Technologies Ltd；A 文献公开日：2022-03-23。
- [专利原文](https://patents.google.com/patent/GB2599053A/en) · [原始 PDF](https://patentimages.storage.googleapis.com/bc/a1/3e/96bfb80bd0d8d6/GB2599053A.pdf)。
- 本地可读正文：`sources/patent_fulltext.txt`（含权利要求），经公开文本代理获取，存在 OCR 错字；公式和数字以 PDF 为准。

## 它的工作方式

```text
外部内存的源区域 → 读模块 → 片内有限缓冲区 → 写模块 → 外部内存的目标区域
                          ↑              ↑
                          └─同步控制通道─┘
```

1. **用嵌套循环和 stride 产生地址。** 对每个维度设置循环次数和步长，读写侧可采用不同顺序，因此能实现转置、NCHW/NHWC 等布局转换。说明书也提到 depth-to-space 等操作；此模型只实现轴置换。
2. **循环次数根据情况变化。** 普通块用标准次数；突发读取带出后续需要的数据时，可以延长本轮循环；到末尾不满块时缩短循环，也可以合并最后的小块。正文 [0083] 将这些情况概括为 A/B/C，B 和 C 不要求是固定常量。
3. **读写并行但保持同步。** 写模块不能消费尚未读入的数据，读模块不能覆盖尚未写出的数据。两侧比较同步计数器，领先太多的一侧暂停。
4. **利用一次 burst 多读到的数据。** 如果一段数据跨越两个对齐的 burst，第二个 burst 可能包含下一段的开头。立即把这些额外元素放入缓冲区里它们应在的位置，下轮跳过已处理的元素，减少重复访存。原文 [00113] 特别将这种做法与保存整条数据的通用 cache 区分。

关键对应关系：

| 原文依据 | 技术点 | 模型位置 |
|---|---|---|
| 权利要求 1、12；[0085]–[0088] | 读模块、缓冲、写模块及同步/重叠执行 | `model.py:simulate` |
| 权利要求 2、13；[0082]、[0089] | 嵌套循环与步长 | `LoopNest`、`make_tiles` |
| 权利要求 4、9；[0096]–[0098] | 根据外层末轮缩短内层循环 | `make_tiles` 的边缘块大小 |
| 权利要求 10、11、21；[0091]–[0094] | 同步计数器与暂停 | `produced` / `consumed` |
| 权利要求 6、7、18；[00100]–[00114] | burst 对齐、提前处理多读出的元素、合并尾段 | `burst_demo.py` |

注意：说明书 [00137] 的 “aspects” 列表与文末正式 Claims 编号不同，上表采用正式 Claims 编号。

## 最简单的转置例子

行优先矩阵 A，形状 H×W，转置后 B 的形状 W×H。对一个元素：

```python
source_address = source_base + row * W + column
destination_address = destination_base + column * H + row
```

模型将完整操作切成小 tile，读入 tile 后改变缓冲区读取顺序，再写到目标地址。没有用 `numpy.transpose` 执行模型本身；NumPy 仅作为独立校验依据。

同步规则采用一个容易理解的简化：P 是已完整填好的 tile 数，W 是已完全写出的 tile 数，K 是缓冲 bank 数。

```python
reader_can_run = P - W < K
writer_can_run = P > W
# 一个 tile 完全读入后 P += 1；完全写出后 W += 1
```

一个 bank 服务一块数据，bank 编号循环复用。`P-W` 不包含尚未读完的 tile；读侧每次只生产一块，且始终先检查有无空闲 bank。所有判断用当前 tick 开头的计数器值，同一 tick 刚完成的 tile 要到下一 tick 才可消费。

## 运行

Python 3.10+；两个核心模型只用标准库，测试和绘图额外用 NumPy、Matplotlib。

```bash
cd gb2599053-reference-model
python model.py
python burst_demo.py
python -m unittest discover -v
python make_figures.py
```

需要安装测试/绘图依赖时：`python -m pip install -r requirements.txt`。

默认主模型：5×7 的 uint8 矩阵，3×4 tile，4B burst，两个 bank，读周期 1、写周期 2，源地址偏移 1B，包含不对齐访问和不完整边缘块。

- `results/result.json`：输入、输出、形状、访存统计。
- `results/trace.csv`：逐 tick 的读写事件与同步计数器。
- `results/simulation.png`：转置结果、同步轨迹和单/双 bank 对比。
- `results/burst_comparison.json`：突发读取优化的四种配置对比。

![转置结果、同步轨迹与缓冲区对比](results/simulation.png)

更改为 NCHW → NHWC：

```bash
python model.py --shape 1 3 5 7 --axes 0 2 3 1 --tile 1 2 3 4 --out results_nhwc
```

Python 调用：

```python
from model import simulate
result = simulate([1, 2, 3, 4, 5, 6], (2, 3), (1, 0), (2, 2), burst=4)
assert result['output'] == [1, 4, 2, 5, 3, 6]
```

## 已运行结果

主模型默认案例：输出正确，4 个 tile，16 次读 burst、18 次写 burst，内部数据容量 24B。两个 bank 用 41 个抽象 tick，一个 bank 用 51 个抽象 tick；访存次数相同，差异来自模型允许的读写重叠。

Figure 5 启发的独立示例采用 **3×300 个 uint8 元素、128B burst**。128B 来自原文例子，300 的行长是本参考模型自行选择的非对齐参数。

| 配置 | 读 burst 次数 | 读总线字节数 |
|---|---:|---:|
| 基础方案：固定分段、丢弃额外元素 | 14 | 1792 |
| 只合并短尾段 | 12 | 1536 |
| 只提前保留后续元素 | 10 | 1280 |
| 提前保留 + 合并短尾段 | 10 | 1280 |

四种输出一致。优化配置减少约 **28.6% 的读事务**，不等于整机加速 28.6%。该例的暂存容量上限为 `2 × rows × burst_bytes = 768B`，优化配置实际峰值 516B，与每行总长度无关。外部目标数组不计入片内暂存容量。

## 简化边界

- 这是功能与事务级参考实现，tick 是抽象调度步，不能当作真实时钟周期。未模拟 AXI、DRAM 延迟、仲裁、乱序返回或 SRAM 端口冲突；允许同一 tick 一个读 burst 和一个写 burst。
- 主模型用完整 tile 作为同步单位；专利允许在不同嵌套层级同步、按具体变换设置阈值。本模型也未实现硬件计数器回绕。
- 每元素按 1B 建模；内部容量数字只指数据，不计 Python 对象、地址描述符或控制元数据。实际执行前预生成地址序列是软件仿真的便利，硬件可逐步产生。
- 主模型采用行优先和轴置换；图 1 示例采用列优先。结果的布局定义不同，但地址重排原理相同。
- 主模型使用 masked write 保护不属于当前 tile 的目的字节。Figure 5 模型专门演示读侧优化，未将该优化接入主模型，也不统计输出写 burst；因此不能把两者收益相加。
- 外部源/目标使用分离区域，尾部 burst 有合法 padding。本模型不支持任意重叠的原地转置。
- 原文 Figure 4 的不规则末尾是 4×3×10 + 10 + 5 = 135 个有效元素，而固定循环会访问 150 个位置。主模型用规则张量的边缘 tile 演示同类循环缩短，并未声称逐项复刻 Figure 4。

测试包含与 NumPy 对照的多维轴置换、不对齐地址、尾块、单/双/多 bank、读写背压及 burst 优化的随机形状。测试证明这些建模范围内的功能正确性，不证明硬件性能或专利全部实施方式。
