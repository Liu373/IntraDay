对，你的理解基本正确。**Intraday Balance Forecast（日内余额预测）和 End-of-Day Balance Forecast（日终余额预测）是两个很自然的对照。**

而且，如果你们是给银行或者金融机构的 client 做这个项目，我觉得这是一个非常值得深入研究的 time series modeling 场景。它涉及传统的时间序列预测、客户行为分析、支付交易建模，以及流动性风险管理（Liquidity Risk Management）。

我先假设你们的 client 是银行，目的是帮助 Treasury 或者 Liquidity Management Team 预测未来的资金需求。

---

# 1. 什么是 Intraday Balance？

Intraday 就是 **within a business day（一个营业日之内）**。

假设银行有一个账户，今天早上 opening balance 是 $100 million。

| Time | Cash Inflow | Cash Outflow | Account Balance |
|---|---:|---:|---:|
| 8:00 AM | — | — | $100M |
| 9:00 AM | $20M | $10M | $110M |
| 10:00 AM | $5M | $40M | $75M |
| 11:00 AM | $10M | $50M | $35M |
| 12:00 PM | $5M | $55M | **-$15M** |
| 1:00 PM | $60M | $10M | $35M |
| 2:00 PM | $30M | $15M | $50M |
| 3:00 PM | $50M | $10M | $90M |
| 4:00 PM | $30M | $5M | $115M |
| 5:00 PM | $15M | $10M | $120M |

如果我们画成一个 time series，大概是这样：

```text
Balance ($M)

 120 |                                      ●───●
 100 | ●───●                               /
  80 |      \──●                       ●──/
  60 |          \                     /
  40 |           ──●           ●───●
  20 |              \         /
   0 |---------------\-------/--------------------
 -20 |                ───●───
     |
       8   9  10  11  12   1   2   3   4   5
                     Time
```

这个例子非常重要。

如果只看 EOD Balance：

- Opening Balance = $100M
- Closing Balance = $120M
- Net Cash Flow = +$20M

看起来这一天资金情况非常健康。

但是如果看 Intraday Balance：

- Minimum Balance = -$15M
- Minimum Balance Time = 12:00 PM
- Maximum Drawdown from Opening Balance = $115M
- 如果账户不能透支，中午就需要至少 $15M 的额外资金支持。

**即使银行在一天结束的时候有充足的资金，它仍然可能在一天当中的某一个时间点出现 liquidity shortfall。**

这就是银行为什么需要做 Intraday Liquidity Forecasting。

Basel Committee 专门发布过 [Monitoring tools for intraday liquidity management（BCBS 248）](https://www.bis.org/publ/bcbs248.htm)，其中就涉及日内流动性使用量、日初可用流动性、具有特定时间要求的支付义务等。

---

# 2. Intraday Forecast 为什么比 EOD Forecast 更复杂？

我认为主要有以下六个方面。

## 2.1 Higher Frequency Data（更高频率的数据）

| Dimension | EOD Forecast | Intraday Forecast |
|---|---|---|
| Time granularity | Daily | 1 min / 5 min / 15 min / 1 hour |
| Observations per day | 1 | 24–1,440，按全天计算 |
| Forecast horizon | Next day / week / month | Next 15 min / hour / remaining day |
| Seasonality | Weekly / Monthly / Yearly | Intraday + Weekly + Monthly + Yearly |
| Noise | 相对较低 | 通常较高 |
| Forecast updating | Daily | Real-time / Near real-time |
| Payment timing | 相对不敏感 | 非常重要 |
| Liquidity shortfall | 日终缺口 | 任意时点的缺口 |

假设有三年的历史数据，每年250个营业日，每天12小时。

| Frequency | Observations |
|---|---:|
| Daily | 750 |
| Hourly | 9,000 |
| 30 minutes | 18,000 |
| 15 minutes | 36,000 |
| 5 minutes | 108,000 |
| 1 minute | 540,000 |

这里有一个很容易忽略的问题。

虽然你有36,000个15分钟级别的 observations，但是你依然只有750个独立的营业日，甚至只有36个月末和12个季末。

所以高频数据量大，并不意味着你有足够多的独立历史事件去训练一个复杂的 Deep Learning Model。

---

## 2.2 Multiple Seasonality（多重季节性）

这是 Intraday Forecast 非常重要的一个特点。

通常的 daily time series 可能主要考虑：

- Day-of-week effect
- Month-end effect
- Quarter-end effect
- Holiday effect
- Year-end effect

而 Intraday Forecast 还需要考虑一天内部的规律。

例如：

| Time | Potential Behavior |
|---|---|
| 8:00 AM | Opening settlement |
| 9:00 AM | Corporate payment processing |
| 10:00 AM | Large-value transactions |
| 12:00 PM | Lower transaction activity |
| 2:00 PM | Securities settlement |
| 4:00 PM | Payment cutoff approaching |
| 5:00 PM | End-of-day funding adjustment |

这些只是示意，实际规律取决于 client 的业务。

而且不同的 seasonality 之间可能存在 interaction。

例如：

- Monday 9 AM 和 Friday 9 AM 的行为不同。
- 普通工作日的 3 PM 和月末的 3 PM 不同。
- 节假日前一天的下午可能有大量提前支付。
- Quarter-end 的资金调拨规律可能比较特殊。

我们可以把它概念性地表示成：

$$
Y_t =
Trend_t
+ S_t^{Intraday}
+ S_t^{Weekly}
+ S_t^{Monthly}
+ S_t^{Holiday}
+ Interaction_t
+ \epsilon_t
$$

这也是为什么 NeuralProphet、GAM、Dynamic Harmonic Regression 等方法值得考虑。

---

## 2.3 Transaction Timing Uncertainty（交易发生时间的不确定性）

我觉得这是 Intraday Balance Forecast 和 EOD Balance Forecast 最本质的区别之一。

假设今天确定会有两笔交易：

- Cash Inflow = $100M
- Cash Outflow = $100M

Opening Balance = $50M。

### Scenario A

| Time | Transaction | Balance |
|---|---:|---:|
| 8 AM | Opening | $50M |
| 10 AM | +$100M | $150M |
| 2 PM | -$100M | $50M |

### Scenario B

| Time | Transaction | Balance |
|---|---:|---:|
| 8 AM | Opening | $50M |
| 10 AM | -$100M | **-$50M** |
| 2 PM | +$100M | $50M |

两个 Scenario 的：

- Total Inflow 完全相同
- Total Outflow 完全相同
- EOD Balance 完全相同

但是 Scenario B 存在 $50M 的日内资金缺口。

所以 Intraday Forecast 需要同时解决两个问题：

1. **How much money will move?**
2. **When will the money move?**

这意味着即使你把 transaction amount 预测得非常准确，如果 transaction timing 预测错了，仍然可能产生很大的 liquidity forecast error。

---

## 2.4 Large and Irregular Transactions（大额且不规律的交易）

银行交易数据可能具有以下统计特征：

- Heavy-tailed distribution
- High skewness
- Extreme values
- Sudden jumps
- Heteroscedasticity
- Zero-inflated cash flows

例如，大部分15分钟内的资金流动只有 $1M–$5M，但是偶尔会有一笔 $200M 的 corporate payment。

这对于传统 time series model 和 LSTM 都是一个挑战。

尤其需要注意，**这些 outliers 很可能恰恰是业务最关心的风险事件。**

如果我们直接进行 winsorization 或者删除所有极端值，可能会让模型的 RMSE 变好，但是降低模型识别 liquidity risk 的能力。

我会考虑把交易分成：

| Transaction Type | Modeling Approach |
|---|---|
| Regular recurring payments | Time series / ML |
| Scheduled large payments | Known future cash flow |
| Unscheduled large payments | Event probability + severity model |
| Small retail transactions | Aggregate statistical model |
| Treasury funding transactions | 单独建模或作为已知决策输入 |

---

## 2.5 Real-Time Forecast Updating（实时更新）

EOD Forecast 可能每天早上运行一次就够了。

但是 Intraday Forecast 很可能需要每15分钟重新运行一次。

例如：

| Forecast Origin | Available Information | Forecast Target |
|---|---|---|
| 8:00 AM | Historical data + Opening balance | 8:15 AM–5 PM |
| 9:00 AM | Actual data through 9 AM | 9:15 AM–5 PM |
| 11:00 AM | Actual data through 11 AM | 11:15 AM–5 PM |
| 2:00 PM | Actual data through 2 PM | 2:15 PM–5 PM |
| 4:00 PM | Actual data through 4 PM | 4:15 PM–5 PM |

这叫做 **Rolling Forecast / Intraday Reforecasting**。

比如早上8点的时候，模型预计10点会收到 $100M。

但是到了10点，这笔钱还没有到账。

那么模型需要判断：

- 这笔钱是 delayed payment 吗？
- 今天还会到账吗？
- 预计什么时候到账？
- 未来几个小时的资金缺口会增加多少？

因此，State Space Model、Kalman Filter 等动态更新方法也非常值得考虑。

---

## 2.6 Asymmetric Forecasting Risk（预测错误的成本不对称）

假设模型预测中午的 balance 是 $50M。

| Scenario | Forecast | Actual | Absolute Error |
|---|---:|---:|---:|
| A | $50M | $100M | $50M |
| B | $50M | $0M | $50M |

从 MAE 或 RMSE 的角度来看，这两个错误是一样的。

但是从银行 Treasury 的角度来看，Scenario B 可能更加危险。

因为模型高估了银行可用的资金，可能导致银行没有提前安排足够的 funding。

因此，我会非常建议这个项目考虑 **Probabilistic Forecasting 和 Quantile Regression**。

例如模型输出：

| Time | P05 | P50 | P95 |
|---|---:|---:|---:|
| 9 AM | $80M | $100M | $120M |
| 10 AM | $40M | $75M | $110M |
| 11 AM | $5M | $50M | $95M |
| 12 PM | **-$30M** | $25M | $80M |
| 1 PM | $10M | $60M | $110M |

虽然中午的 median forecast 是正的 $25M，但是5th percentile 已经是负的 $30M。

这就可以给 Treasury Team 提供 early warning。

---

# 3. 建模之前最重要的问题：我们到底预测什么？

如果我是这个项目的 Model Development Lead，我会首先和 client 确认 Target Variable。

因为 Intraday Balance Forecast 至少可以有以下几种建模方式。

## Approach 1：Direct Balance Forecast

直接预测未来的 Balance。

$$
\hat{B}_{t+h}
=
f(B_t,B_{t-1},...,X_t)
$$

例如：

```text
Historical Balance
        +
Calendar Features
        +
Transaction Features
        ↓
   LSTM / LightGBM
        ↓
Future Balance
```

优点：

- Implementation simple
- 直接对应业务需求
- 可以利用 balance 的 autocorrelation

缺点：

- Balance level 可能存在 non-stationarity。
- 容易过度依赖当前 balance。
- 对未来资金变化的解释能力有限。
- 模型表现可能看起来很好，但主要来自 balance persistence。

尤其需要注意，一个非常简单的模型：

$$
\hat B_{t+1}=B_t
$$

可能就已经有很高的 $R^2$。

所以一定要和这个 persistence baseline 比较。

---

## Approach 2：Net Cash Flow Forecast

这是我个人比较推荐的方法之一。

根据账户余额的 accounting identity：

$$
B_t=B_{t-1}+Inflow_t-Outflow_t
$$

定义：

$$
NCF_t=Inflow_t-Outflow_t
$$

那么：

$$
B_{t+h}
=
B_t+\sum_{i=1}^{h}NCF_{t+i}
$$

我们可以先预测未来每15分钟的 Net Cash Flow，再 reconstruct balance。

```text
Current Balance = $100M

          Forecast
             ↓
9:15 AM    -$10M  → Balance = $90M
9:30 AM    +$15M  → Balance = $105M
9:45 AM    -$30M  → Balance = $75M
10:00 AM   -$20M  → Balance = $55M
```

优势：

- 更符合资金变化的经济逻辑。
- Cash flow 有可能比 balance level 更接近平稳序列。
- 可以解释 balance 为什么上升或者下降。
- 可以直接使用最新的 actual balance 更新预测。

潜在的问题是多步预测时 cash flow error 会累积，需要专门验证。

---

## Approach 3：Separate Inflow and Outflow Forecast

分别建立两个模型。

$$
\widehat{Inflow}_{t+h}=f_1(X_t)
$$

$$
\widehat{Outflow}_{t+h}=f_2(X_t)
$$

然后：

$$
\hat B_{t+h}
=
B_t+
\sum_{i=1}^{h}
(\widehat{Inflow}_{t+i}
-\widehat{Outflow}_{t+i})
$$

对应的 architecture：

```text
                 Historical Data
                        │
              Feature Engineering
                        │
            ┌───────────┴───────────┐
            ↓                       ↓
      Inflow Model            Outflow Model
            │                       │
            ↓                       ↓
     Predicted Inflow        Predicted Outflow
            │                       │
            └───────────┬───────────┘
                        ↓
              Predicted Net Flow
                        +
                Current Balance
                        ↓
             Future Balance Path
```

我认为这是非常适合银行业务的一种设计。

因为 Cash Inflow 和 Cash Outflow 的 driving factors 可能完全不同。

例如：

- Outflow 可能有大量已知的 payment instructions。
- Inflow 可能更多取决于外部 counterparty 的行为。
- 两者的 timing uncertainty 可能不同。
- 两者的 transaction amount distribution 可能不同。

如果需要计算预测区间，还需要保留 inflow 和 outflow 之间的相关性，不能简单地将它们各自的分位数相减。

---

## Approach 4：Hybrid Model — Known + Unknown Cash Flow

**如果 client 有比较丰富的 transaction-level data，我最推荐优先研究这个方案。**

将未来现金流分成两部分：

$$
NCF_t =
KnownFlow_t + UnknownFlow_t
$$

例如：

### Known / Scheduled Cash Flow

- Scheduled payment
- Confirmed settlement
- Payroll instructions
- Contractual cash flow
- Confirmed funding arrangement

### Unknown / Unscheduled Cash Flow

- Unexpected customer withdrawal
- Unscheduled corporate payment
- Incoming customer transfer
- Unexpected large-value transaction

最终：

$$
\boxed{
\hat B_{t+h}
=
B_t+
\sum_{i=1}^{h}
\left(
KnownFlow_{t+i}
+
\widehat{UnknownFlow}_{t+i}
\right)
}
$$

其中，对于金额已知但到账时间不确定的交易，还可以单独建立 timing model。

这样做的一个好处是，模型可以集中学习真正具有不确定性的部分。

---

# 4. 除了 LSTM 和 NeuralProphet，还有什么 Methodology？

我会把候选方法分成五大类。

| Category | Methodology | 推荐程度 | 主要优势 |
|---|---|---|---|
| Benchmark | Historical Intraday Profile | ★★★★★ | 建立基本比较基准 |
| Statistical | SARIMAX | ★★★ | 传统可解释性 |
| Statistical | Dynamic Harmonic Regression | ★★★★ | 多重季节性 |
| Statistical | State Space / Kalman Filter | ★★★★★ | 实时动态更新 |
| Statistical | GAM | ★★★★ | 非线性与可解释性 |
| Machine Learning | XGBoost | ★★★★★ | 非线性和交互效应 |
| Machine Learning | LightGBM | ★★★★★ | 高频数据与计算效率 |
| Machine Learning | CatBoost | ★★★★ | 大量类别变量 |
| Deep Learning | LSTM / GRU | ★★★★ | Sequential dependency |
| Deep Learning | TCN | ★★★★ | 长序列与并行计算 |
| Deep Learning | TFT | ★★★★★ | 多变量、多步、概率预测 |
| Deep Learning | N-BEATS / N-HiTS | ★★★★ | Multi-horizon forecasting |
| Hybrid | NeuralProphet | ★★★★ | 季节性和自回归 |
| Probabilistic | DeepAR | ★★★★ | 多账户概率预测 |
| Event-based | Hawkes Process | ★★★ | 交易发生时间与聚集性 |
| Simulation | Monte Carlo Simulation | ★★★★★ | Liquidity shortfall risk |

这里的星级是我针对这个项目的研究优先级，实际 performance 需要通过 backtesting 来确定。

下面几个模型我会重点考虑。

---

# 5. LightGBM / XGBoost

**我甚至会建议你们在开发 LSTM 之前，先建立一个 LightGBM Model。**

很多人一提到 time series 就会直接想到 LSTM、ARIMA 或者 Transformer。

但是通过适当的 feature engineering，tree-based model 同样可以用于 time series forecasting，而且非常适合结构化的银行交易数据。

## 5.1 Feature Engineering

假设我们使用15分钟作为一个时间单位。

可以考虑以下变量。

| Category | Feature | Description |
|---|---|---|
| Balance | `current_balance` | 当前余额 |
| Balance | `opening_balance` | 当日初始余额 |
| Lag | `netflow_lag_1` | 过去15分钟资金流 |
| Lag | `netflow_lag_4` | 一小时前资金流 |
| Lag | `netflow_prev_day_slot` | 上一个营业日相同时段 |
| Lag | `netflow_prev_week_slot` | 上周相同时段 |
| Rolling | `rolling_mean_1h` | 过去一小时平均资金流 |
| Rolling | `rolling_std_2h` | 过去两小时波动性 |
| Cumulative | `cumulative_inflow` | 今日累计流入 |
| Cumulative | `cumulative_outflow` | 今日累计流出 |
| Transaction | `transaction_count` | 交易数量 |
| Transaction | `large_payment_count` | 大额交易数量 |
| Calendar | `hour` | 小时 |
| Calendar | `minute` | 分钟 |
| Calendar | `day_of_week` | 星期几 |
| Calendar | `is_month_end` | 是否月末 |
| Calendar | `is_quarter_end` | 是否季末 |
| Calendar | `is_pre_holiday` | 是否节假日前 |
| Business | `time_to_cutoff` | 距离支付截止时间 |
| Business | `scheduled_inflow` | 已知未来资金流入 |
| Business | `scheduled_outflow` | 已知未来资金流出 |
| Forecast | `forecast_horizon` | 预测未来多少分钟 |

然后：

$$
\hat{Y}_{t+h}=LightGBM(X_t,h)
$$

它可以自动学习类似下面的 interaction：

```text
IF Month End
AND Time > 3 PM
AND Cumulative Outflow is High
AND Scheduled Inflow is Low
THEN Higher Liquidity Shortfall Risk
```

对于银行 client，还有一个优势是可以使用 SHAP 做 model explanation，帮助解释某一次 forecast 为什么特别低。

从 Model Risk Management 的角度，也比较容易建立 challenger model 和 feature-level diagnostics。

---

# 6. Temporal Fusion Transformer（TFT）

如果你问我，除了 LSTM，还有什么 Deep Learning Model 特别值得研究，我会推荐 **Temporal Fusion Transformer**。

它的结构尤其适合你们现在这个 use case。

因为 Intraday Balance Forecast 通常会有三类不同的 input。

### ① Static Features

不会随时间频繁变化的变量。

- Account ID
- Currency
- Account type
- Business segment
- Legal entity
- Customer segment

### ② Historical Observed Features

只有交易实际发生后才知道的变量。

- Historical balance
- Actual inflow
- Actual outflow
- Transaction count
- Historical volatility

### ③ Known Future Features

在预测的时候，就已经知道未来取值的变量。

- Future time of day
- Future day of week
- Month-end indicator
- Holiday indicator
- Scheduled payment
- Settlement cutoff
- Forecast horizon

TFT 可以在一个 architecture 里面处理这些不同类型的 input。

```text
 Static Features ────────────────┐
                                 │
 Historical Observations ────────┤
                                 ├──→ TFT
 Known Future Features ──────────┤      │
                                 │      ↓
 Historical Balance ─────────────┘   Multi-Horizon
                                      Forecast
                                          │
                              ┌───────────┼───────────┐
                              ↓           ↓           ↓
                             P05         P50         P95
```

### TFT vs. LSTM

| Capability | Standard LSTM | TFT |
|---|---|---|
| Sequential dependency | Yes | Yes |
| Long-range dependency | 有一定局限 | Attention mechanism |
| Static features | 需要额外设计 | 原生支持 |
| Known future inputs | 需要额外设计 | 原生支持 |
| Multi-horizon forecast | 需要设计输出结构 | 原生设计目标 |
| Quantile forecast | 可以实现 | 常用设计 |
| Variable selection | 需要额外实现 | 内置机制 |
| Complexity | Medium | High |
| Data requirement | High | 通常更高 |

如果 client 有很多账户、多币种、多年高频数据，以及 scheduled payment information，我会把 TFT 作为一个很重要的 candidate model。

---

# 7. State Space Model / Kalman Filter

这是我认为非常容易被忽略，但是特别适合 Intraday Forecast 的方法。

假设每天都有一个典型的 intraday cash flow pattern。

但是今天的资金流动可能整体偏高或者偏低。

可以定义：

$$
Y_t=\mu_t+S_t+\beta X_t+\epsilon_t
$$

其中：

- $\mu_t$ 是动态变化的 underlying level。
- $S_t$ 是日内季节性。
- $X_t$ 是外部解释变量。
- $\epsilon_t$ 是 observation noise。

动态状态可以表示成：

$$
\mu_t=\mu_{t-1}+\eta_t
$$

每当有新的 actual observation 进来，Kalman Filter 可以更新对当前状态的估计。

例如：

```text
8:00 AM
Historical Pattern → Initial Forecast

9:00 AM
Actual Outflow > Expected Outflow
           ↓
Update Estimated State
           ↓
Revised Remaining-Day Forecast

10:00 AM
Additional Unexpected Outflow
           ↓
Update Estimated State Again
           ↓
New Remaining-Day Forecast
```

它的优势包括：

- 实时更新速度快
- 可以估计 uncertainty
- 具有比较清晰的统计解释
- 不一定需要特别大量的数据
- 可以和其他 ML Model 结合

例如：

$$
FinalForecast_t =
LightGBMForecast_t+
KalmanResidualAdjustment_t
$$

这是一个值得尝试的 hybrid approach。

对于大额跳跃交易，标准线性高斯 Kalman Filter 可能需要额外的 robust adjustment 或者独立事件模型。

---

# 8. Transaction-Level Modeling（我觉得这个也很有意思）

如果 client 能够提供每一笔 transaction 的数据，你们甚至可以把这个问题拆成类似保险精算、信用风险建模里面的 **Frequency-Severity Model**。

这个思路和你之前做 Credit Risk Model 的经验有一些相似之处。

假设未来15分钟的总资金流出为：

$$
Outflow_t=\sum_{i=1}^{N_t}A_{i,t}
$$

其中：

- $N_t$ = Number of transactions
- $A_{i,t}$ = Transaction amount

那么可以分别建模。

## Model 1：Transaction Frequency

预测未来会发生多少笔交易。

可以考虑：

- Poisson Regression
- Negative Binomial Regression
- Zero-inflated Model
- Hawkes Process
- LightGBM Poisson Objective

## Model 2：Transaction Severity

预测每笔交易的金额。

可以考虑：

- Lognormal Distribution
- Gamma Regression
- Tweedie Model
- Quantile Regression
- Gradient Boosting

## Model 3：Transaction Timing

预测交易什么时候发生。

可以考虑：

- Survival Analysis
- Hazard Model
- Point Process
- Hawkes Process

最后利用 Monte Carlo Simulation 生成很多条可能的 balance path。

```text
Transaction Frequency Model
              +
Transaction Amount Model
              +
Transaction Timing Model
              ↓
     Monte Carlo Simulation
              ↓
    10,000 Possible Balance Paths
              ↓
      Liquidity Risk Measures
```

当然，模拟时需要考虑交易金额、频率、交易时点以及 inflow/outflow 之间的相关性。

这种方法的优势在于，你可以直接回答 Treasury Team 非常关心的问题。

例如：

- 今天发生 overdraft 的概率是多少？
- 今天最低余额可能是多少？
- 最可能在哪个时间段出现资金缺口？
- 为了达到99%的资金充足概率，需要准备多少 liquidity buffer？

这就从单纯的 Time Series Forecasting 拓展到了 **Intraday Liquidity Risk Modeling**。

---

# 9. NeuralProphet 在这个项目中是否合适？

我觉得非常值得作为一个 candidate，尤其适合建立一个具有清晰季节性结构的模型。

NeuralProphet 可以结合：

$$
Y_t =
Trend_t+
Seasonality_t+
AutoRegression_t+
Events_t+
Regressors_t+
\epsilon_t
$$

对于 Intraday Balance Forecast，你可以考虑：

| Component | Example |
|---|---|
| Trend | 长期账户规模变化 |
| Daily seasonality | 每天不同小时的资金流规律 |
| Weekly seasonality | Monday vs. Friday |
| Yearly seasonality | 年末及年度规律，若历史足够 |
| Events | Holidays / Month-end |
| Autoregression | Historical cash flow |
| Future regressors | Scheduled payments |
| Lagged regressors | Historical transaction count |

但是，它可能在以下情况下遇到挑战：

- 大额随机交易频繁
- 非线性 interaction 很强
- 日内行为经常发生 structural change
- 多账户之间存在复杂关联
- Extreme liquidity events 较多

所以我会把 NeuralProphet 和 LightGBM、LSTM 放在同一套 backtesting framework 里面比较。

---

# 10. LSTM 在这个场景下应该怎么设计？

结合你现在打开的 `lstm_panel_pd_example.py` 所代表的 Panel PD 建模场景，这两个问题在数据组织上可以有很多共通之处。

| Dimension | Panel PD Model | Intraday Balance Model |
|---|---|---|
| Entity | Borrower / Firm | Account / Currency / Entity |
| Time | Month / Quarter | 15-minute interval |
| Target | Default indicator | Balance / Cash flow |
| Model type | Classification | Regression / Probabilistic |
| Historical sequence | Past 12 months | Past several business days |
| Static features | Industry / Rating | Currency / Account type |
| Dynamic features | Financial ratios | Transaction activity |
| Output | Probability of default | Future balance path |
| Loss | Binary cross-entropy | MAE / Huber / Quantile loss |

假设：

- 每天12个小时
- 每15分钟一个 observation
- 每天48个 time steps
- 使用过去5个营业日
- 每个时间点有20个 features
- 预测未来2小时

那么：

```text
Input Shape

(batch_size, 240, 20)

240 = 5 days × 48 time steps
20  = Number of features
```

Output 可以设计成：

```text
Output Shape

(batch_size, 8)

8 = 2 hours × 4 intervals per hour
```

模型结构可以是：

```text
Historical Sequence
    (240, 20)
         ↓
   LSTM (64 units)
         ↓
      Dropout
         ↓
   LSTM (32 units)
         ↓
    Dense (32)
         ↓
    Dense (8)
         ↓
Forecast Next 8 Intervals
```

如果需要同时预测 P05、P50、P95：

```text
Output Shape

(batch_size, 8, 3)
```

使用 Quantile Loss 进行训练。

如果还有未来已知的 scheduled payments，我会设计一个额外的 future covariate input branch，或者使用 Encoder-Decoder LSTM。

还需要注意跨营业日的处理，不能直接让模型把昨天下午最后15分钟和今天早上最初15分钟当成普通连续的两个时间点。

---

# 11. Model Validation 应该特别注意什么？

这部分对于银行 client 来说非常重要。

## 11.1 Time-Based Backtesting

不能直接 random train-test split。

应该使用 Rolling Window 或者 Expanding Window。

```text
          Train              Test
Fold 1   [Jan ─── Jun]       [Jul]

Fold 2   [Jan ─────── Jul]   [Aug]

Fold 3   [Jan ───────── Aug] [Sep]

Fold 4   [Jan ─────────── Sep] [Oct]
```

同时在每一个 test day 内部模拟真实的 forecast origin。

例如：

- 8 AM forecast
- 10 AM forecast
- 12 PM forecast
- 2 PM forecast
- 4 PM forecast

分别评价剩余时间段的 forecast performance。

## 11.2 Data Leakage

这个项目很容易发生一种比较隐蔽的 leakage。

例如你在上午9点进行预测。

历史数据库里面显示今天下午3点有一笔 $100M 的 payment。

但是这笔 payment instruction 实际上是下午1点才提交的。

那么在上午9点的历史回测中，你不能使用这笔交易作为 known future payment。

所以需要特别区分：

- Transaction creation time
- Instruction received time
- Scheduled execution time
- Actual execution time
- Settlement time
- Data availability time

**所有 feature 必须严格满足 information available as of forecast time 的要求。**

这可能是整个项目中最重要的数据工程要求之一。

---

## 11.3 Performance Metrics

我不建议只使用 RMSE、MAE 和 $R^2$。

可以设计三层 validation metrics。

### 第一层：Forecast Accuracy

| Metric | Purpose |
|---|---|
| MAE | 平均预测误差 |
| RMSE | 对大误差更加敏感 |
| Mean Error | 是否系统性高估或低估 |
| MASE | 相对于简单基准模型的表现 |
| Horizon-specific MAE | 不同预测期限的准确度 |

由于 balance 可能接近零或者出现负数，MAPE 通常不适合作为主要指标。

### 第二层：Liquidity Risk Accuracy

| Metric | Purpose |
|---|---|
| Minimum Balance Error | 最低余额预测误差 |
| Time-to-Minimum Error | 最低余额发生时间误差 |
| Shortfall Recall | 实际发生缺口时模型是否提前识别 |
| False Alarm Rate | 是否频繁错误预警 |
| Shortfall Amount Error | 资金缺口金额误差 |
| Warning Lead Time | 提前多久发出预警 |

### 第三层：Probabilistic Forecast Accuracy

| Metric | Purpose |
|---|---|
| Pinball Loss | Quantile forecast accuracy |
| Prediction Interval Coverage | 预测区间覆盖率 |
| Interval Width | 预测区间是否过宽 |
| CRPS | 整体概率分布预测表现 |
| Brier Score | Shortfall probability accuracy |

还有一个比较高级但非常重要的细节。

如果 client 关心的是全天最低余额的5%分位数，需要计算：

$$
Q_{0.05}\left(\min_t B_t\right)
$$

它通常不等于：

$$
\min_t Q_{0.05}(B_t)
$$

也就是说，每个时间点分别预测 P05，然后取其中最小值，不能直接当成全天最低余额的 P05。

这也是为什么 joint path simulation 在 liquidity risk modeling 中很有价值。

---

# 12. 如果是我给 Client 做这个项目，我会怎么安排？

我会建议采用一个 **Champion-Challenger Model Development Framework**。

### Phase 1 — Benchmark Models

先理解数据本身有多少 predictability。

- Persistence Model
- Historical Intraday Average
- Historical Intraday Median
- Same Time Previous Business Day
- Same Time Previous Week
- Linear Regression / GAM

### Phase 2 — Statistical and Machine Learning Models

建立主要 candidate models。

- NeuralProphet
- Dynamic Regression
- State Space Model
- LightGBM
- XGBoost

### Phase 3 — Deep Learning Models

评估复杂模型是否具有额外的 predictive power。

- LSTM
- GRU
- TCN
- Temporal Fusion Transformer
- N-HiTS

### Phase 4 — Probabilistic Forecasting

将 point forecast 扩展到 liquidity risk forecast。

- Quantile LightGBM
- Quantile LSTM
- TFT
- Monte Carlo Simulation
- Forecast interval calibration

### Phase 5 — Production and Monitoring

- Intraday forecast refresh
- Actual versus forecast monitoring
- Forecast bias monitoring
- Data drift
- Model performance deterioration
- Liquidity shortfall early warning
- Fallback model

---

# 13. 我最推荐的五个 Candidate Models

如果项目时间和预算有限，我会优先选择下面五个。

| Priority | Model | Role |
|---|---|---|
| 1 | Historical Intraday Profile | Benchmark |
| 2 | LightGBM + Quantile Regression | Primary ML Candidate |
| 3 | NeuralProphet | Seasonality-based Candidate |
| 4 | LSTM / GRU | Sequential Deep Learning Candidate |
| 5 | Temporal Fusion Transformer | Advanced Multi-horizon Candidate |

如果 Treasury 特别强调实时更新，我还会把 Kalman Filter 纳入其中，或者作为 residual adjustment layer。

值得一提的是，Société Générale 在公开的 AI use case 中披露了其 Intraday Liquidity Steering 项目，使用机器学习实时预测欧元账户的日内余额，并为 Treasury 提供预警，其中也涉及 gradient boosting 等方法。这个案例与你们现在的项目非常相关。[Société Générale – Applying Data and AI, 第8页](https://www.societegenerale.com/sites/default/files/documents/2024-09/applying-data-ia-flagship-use-cases.pdf#page=8)

---

# 14. 在和 Client 开会时，我建议优先问这几个问题

这些问题的答案会直接决定 methodology。

| # | Questions for Client | 为什么重要 |
|---|---|---|
| 1 | What type of balance are we forecasting? | Ledger、available、settlement balance 的定义不同 |
| 2 | What is the primary business objective? | 资金优化还是 liquidity shortfall prevention |
| 3 | What is the required forecast frequency? | 5 min、15 min、hourly |
| 4 | What is the forecast horizon? | Next hour 还是 remaining business day |
| 5 | How frequently should forecasts be refreshed? | 决定实时更新架构 |
| 6 | Is transaction-level data available? | 决定能否做 transaction-level modeling |
| 7 | Are scheduled future payments available? | 决定能否做 hybrid model |
| 8 | How much historical data is available? | 决定 Deep Learning 的可行性 |
| 9 | Are there multiple accounts and currencies? | 决定是否做 global panel model |
| 10 | Are negative balances permitted? | 决定 shortfall 的定义 |
| 11 | What is the cost of over- versus under-forecasting? | 决定 loss function |
| 12 | Are historical funding interventions recorded? | 避免模型混淆自然资金需求和人为干预 |

尤其是最后一个问题。

假设某一天，银行 Treasury 发现中午即将出现 $100M 的资金缺口，于是提前调拨了 $150M。

那么历史数据中实际观察到的 balance 可能始终是正的。

如果直接使用这些 historical balances 训练模型，模型可能学到一个错误的规律，认为这个时间段从来没有 liquidity risk。

实际上是因为 Treasury 已经进行了 intervention。

这在建模中属于非常值得关注的 **endogeneity / intervention bias** 问题。如果 client 的目标是预测干预之前的资金需求，就需要区分 organic cash flow 和 treasury funding actions。

---

**总结一下我的个人建议。**

你们现在这个项目，我会优先研究下面这个整体方案：

$$
\boxed{
\begin{aligned}
Future\ Balance
={}& Current\ Balance\\
&+ Scheduled\ Cash\ Flow\\
&+ Predicted\ Unscheduled\ Cash\ Flow\\
&+ Dynamic\ Forecast\ Adjustment
\end{aligned}
}
$$

其中：

- **LightGBM** 负责结构化特征和非线性关系。
- **NeuralProphet** 负责研究多重季节性。
- **LSTM** 负责研究 sequential dependency。
- **TFT** 负责研究多变量、多步及概率预测。
- **Kalman Filter** 负责研究实时预测修正。
- **Monte Carlo Simulation** 负责评估资金缺口概率和 liquidity buffer。

这些方法可以先作为独立候选模型进行比较，再根据 out-of-sample performance 决定是否组合。

我觉得这个项目最有价值的地方，是最终能够帮助 client 回答三个业务问题：

1. **How much liquidity will we need?** 需要多少资金？
2. **When will we need it?** 什么时候需要？
3. **How confident are we?** 有多大的把握，出现资金缺口的概率是多少？

这三个问题应该共同决定你们的模型设计。