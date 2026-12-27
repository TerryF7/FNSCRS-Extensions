# FNSCRS-Extensions

[English](../README.md) · [方法与公式](method.md) · [完整结果](results.md) · [实验指南](experiments.md)

符合观众偏好的电影可能有很多，但一轮对话通常只推荐其中几部。针对这种标注不完整的情况，我们在 FNSCRS [1] 的基础上研究了两项改进。

- **按位置调整负样本权重（E）**　微调时，仅在增强列表中出现的电影越靠前，模型对它的负向惩罚就越轻。
- **自适应历史重排（F）**　模型难以区分候选电影时，优先考虑训练对话中提到相同电影后经常推荐的影片。

## 模型架构

![训练时屏蔽同轮其他正例，并按位置给增强候选降权。推理时融合模型分数和电影共现分数，在前 50 名内重排并返回前 10 名。](architecture.svg)

**(a) 训练**　E 屏蔽同轮其他真实正例 [2]，再对仅见于增强列表的候选降权。

**(b) 推理**　F 根据预测熵 *H*、历史支持度 *R* 和验证集选定的系数 *λ*，融合模型分数 *z* 与协同过滤分数 *c* [3]。重排保持 Recall@50 不变，无需再次调用模型。

## 实验结果

我们在 FNSCRS 原始测试划分上评估了 **Qwen3.5-9B**，随机种子为 42。过滤对话历史中已提及的电影后，ReDial 有 **4,036** 个测试目标，INSPIRED 有 **161** 个。R 和 N 分别表示 Recall 和 NDCG，单位为百分比。每列最高值加粗，并列时全部标出。

| 方法 | ReDial R@1 | R@10 | N@10 | INSPIRED R@1 | R@10 | N@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-9B（仅真实数据） | 3.32 | 19.75 | 10.33 | 3.11 | 17.39 | 10.02 |
| A · FNSCRS [1]（R@50 选模） | 4.16 | 21.51 | 11.51 | 4.97 | 18.01 | 10.22 |
| B · FNSCRS 对照（R@10 选模） | 4.09 | 22.10 | 11.70 | 8.07 | 27.95 | 17.24 |
| C · 屏蔽同轮其他正例 [2] | 4.01 | 21.95 | 11.61 | 7.45 | **30.43** | 17.96 |
| D · 统一降权 | 4.04 | 22.35 | 11.85 | **9.32** | 29.19 | **18.01** |
| E · 位置降权（本文） | 4.14 | 22.27 | 11.93 | **9.32** | 29.19 | 17.87 |
| F · 自适应历史重排（本文） | **4.53** | **22.65** | **12.29** | **9.32** | 29.19 | 17.87 |

**选模说明**　纯 Qwen 和 FNSCRS 复现组（A）按验证集 R@50 选模，B–E 按验证集 R@10 选择最终权重，F 复用 E 的权重。**算法提升以 B 为基线。** A 和 B 均使用普通交叉熵，但两组分别训练，选模规则也不同。B 相对 A 的 R@10 增幅（ReDial +0.59、INSPIRED +9.94 个百分点）不计入算法提升。

### 主要发现

- **完整方法（F − B）**　R@10 在 **ReDial 上提高 0.55 个百分点**（前十命中净增 22 个），在 **INSPIRED 上提高 1.24 个百分点**（净增 2 个）。所有差值均在舍入前计算。
- **训练阶段（E − B）**　屏蔽同轮其他正例并按位置降权后，ReDial 和 INSPIRED 的 R@10 分别提高 0.17 和 1.24 个百分点，两个差值的 95% 区间均包含 0。在平均权重相同的条件下，位置降权相比统一降权（E − D）在 ReDial 上少命中 3 个前十目标，在 INSPIRED 上持平。
- **推理阶段（F − E）**　固定模型权重后，历史重排使 ReDial 前十命中净增 15 个，R@10 提高 0.37 个百分点，差值区间包含 0。NDCG@10 提高 0.37 个百分点，未经多重比较校正的配对 95% 区间为 [+0.01, +0.72]。INSPIRED 验证集选出的重排系数为 0，排名保持不变。

## 快速开始

在仓库根目录使用 Python 3.12 运行两个 CPU 示例。示例使用虚构数据，无需下载模型。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 numpy==1.26.4
python -m examples.movie_night
python -m examples.negative_weights
```

第一个示例中，30 条提到《桤木码头的雾》（Fog Over Alder Pier）的模拟训练记录里，有 24 条随后推荐了《灯塔密码》（The Lighthouse Cipher）。模型给前两部电影的分数很接近，历史共现让《灯塔密码》升至第一。

```text
重排前                      重排后
1. Birch Street Cafe        1. The Lighthouse Cipher ↑
2. The Lighthouse Cipher    2. Birch Street Cafe     ↓
3. Paper Comets             3. Paper Comets
```

## 实验复现

**CPU 检查**使用随机初始化的微型 Qwen 验证训练和断点续跑。运行后，`resume_exact` 和 `weights_updated` 都应为 `true`。

```bash
python -m pip install -r requirements.txt
python -m examples.tiny_qwen
python -m unittest discover -s tests -v
```

**完整实验**从真实对话微调开始。运行命令行工具需要 FNSCRS 数据、Qwen3.5-9B 权重、在增强数据上预训练的适配器和支持 BF16 的硬件。上表来自原始研究实验，两套测试划分此前均已使用。仓库中的实现已在 CPU 上用合成数据验证。

## 参考文献

1. Xu 等（ACL 2025）。[Beyond Single Labels: Improving Conversational Recommendation through LLM-Powered Data Augmentation](https://aclanthology.org/2025.acl-long.758/)。两阶段训练方法（第 3.2 节）。
2. Gupta 等（ICLR 2024）。[Dual-Encoders for Extreme Multi-label Classification](https://proceedings.iclr.cc/paper_files/paper/2024/file/e97d1081481a4017df96b51be31001d3-Paper-Conference.pdf#page=5)。同轮正例屏蔽采用 Decoupled Softmax（公式 5）。
3. Sarwar 等（WWW 2001）。[Item-Based Collaborative Filtering Recommendation Algorithms](https://doi.org/10.1145/371920.372071)。基于物品的协同过滤背景文献。

## 许可证

本项目的原创代码和文档采用 MIT 许可证。数据集和模型权重各自适用原有条款。
