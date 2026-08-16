"""实验可调默认参数。

本文件只放实验输入的正式默认值；类型、合法性校验、序列化和
算法推导关系仍由 ``config.py`` 负责。
"""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent

# 路径与产物
DATASET_ROOT = PROJECT_ROOT / "dataset/Didichuxing/Chengdu/parcel_v2"  # 成都派生包裹目录。
GRAPH_PATH = (
    PROJECT_ROOT / "dataset/Didichuxing/Chengdu/roadnetwork/map_ChengDu"
)  # 成都正式 OSM 地图文件。
LEGACY_GRAPHML_PATH = (
    PROJECT_ROOT / "dataset/Didichuxing/Chengdu/roadnetwork/chengdu.graphml"
)  # 历史 GraphML，成都主 adapter 不得读取。
REGION_NODES_PATH = (
    PROJECT_ROOT
    / "dataset/Didichuxing/Chengdu/roadnetwork/regions/region_nodes.data"
)  # 预计算区域节点文件。
STATION_CENTERS_PATH = (
    PROJECT_ROOT
    / "dataset/Didichuxing/Chengdu/roadnetwork/regions/region_centers.data"
)  # 预计算站点中心文件。
OUTPUT_ROOT = PROJECT_ROOT / "output/chengdu_1h_4platform_10ev_500p_v2"  # 实验输出根目录。
CHECKPOINT_DIR = OUTPUT_ROOT / "checkpoints"  # 检查点目录。
MANIFEST_DIR = OUTPUT_ROOT / "manifests"  # 配置与结果清单目录。
TRAINING_LOG_PATH = OUTPUT_ROOT / "logs/training.jsonl"  # 训练 JSONL 日志路径。
TENSORBOARD_LOG_DIR = OUTPUT_ROOT / "tensorboard"  # TensorBoard 日志目录。

# 路网、区域与站点
SOURCE_EDGE_LENGTH_ATTRIBUTE = "length"  # 路网边长度字段名。
SOURCE_NODE_X_ATTRIBUTE = "x"  # 路网节点横坐标字段名。
SOURCE_NODE_Y_ATTRIBUTE = "y"  # 路网节点纵坐标字段名。
SHORTEST_PATH_SOURCE_CACHE_SIZE = 512  # 最短路源点缓存上限。
STATION_GRID_PARTS = 11  # 旧项目 Station 网格分界点数；产生 (parts-1)^2 个格子。
STATION_BOUNDS_INSET_RATIO = 0.415  # 订单范围两端各收缩比例；保留中心约 17% 服务域。
STATION_GRID_REFERENCE_SOURCE_FILE = "order_20161101"  # 固定用于生成网格的 train 参考源。
REGION_COUNT = (STATION_GRID_PARTS - 1) ** 2  # 全局区域数量，由旧网格推导。
REGION_GENERATION_METHOD = "legacy_station_grid"  # 区域生成方式。
REGION_BOUNDS = None  # 可选区域边界；预计算区域时保持为空。
STATION_COUNT = (STATION_GRID_PARTS - 1) ** 2  # 全局站点数量，由旧网格推导。
STATION_GENERATION_METHOD = "legacy_grid_midpoint"  # 站点生成方式。

# 数据集与需求采样
DATASET_NAME = "chengdu"  # 数据集名称。
DATASET_ADAPTER = "chengdu"  # 数据集适配器。
DATASET_SCHEMA_NAME = "didi_chengdu_parcel_v2"  # 输入包裹数据 schema。
TRAIN_SOURCE_FILES = tuple(f"order_201611{day:02d}" for day in range(1, 11))  # 训练集源文件。
VALIDATION_SOURCE_FILES = tuple(
    f"order_201611{day:02d}" for day in range(11, 21)
)  # 验证集源文件。
TEST_SOURCE_FILES = tuple(f"order_201611{day:02d}" for day in range(21, 31))  # 测试集源文件。
# 平台级源文件映射；各 split 按稳定轮转将文件分配给 P1--P4。
PLATFORM_SOURCE_FILE_MAPPINGS = (
    (
        "P1",
        ("order_20161101", "order_20161105", "order_20161109"),
        ("order_20161111", "order_20161115", "order_20161119"),
        ("order_20161121", "order_20161125", "order_20161129"),
    ),
    (
        "P2",
        ("order_20161102", "order_20161106", "order_20161110"),
        ("order_20161112", "order_20161116", "order_20161120"),
        ("order_20161122", "order_20161126", "order_20161130"),
    ),
    (
        "P3",
        ("order_20161103", "order_20161107"),
        ("order_20161113", "order_20161117"),
        ("order_20161123", "order_20161127"),
    ),
    (
        "P4",
        ("order_20161104", "order_20161108"),
        ("order_20161114", "order_20161118"),
        ("order_20161124", "order_20161128"),
    ),
)  # 平台、训练、验证、测试源文件的显式映射。
SOURCE_CRS = "GCJ-02"  # 原始订单坐标系。
GRAPH_CRS = "EPSG:4326"  # 路网坐标系。
COORDINATE_TRANSFORM = "gcj02_to_wgs84"  # 订单到路网的坐标转换。
MAX_MAP_MATCH_DISTANCE_M = 1_000.0  # 地图匹配最大距离（米）。
PICKUP_COUNT_PER_PLATFORM = 400  # 每个平台抽取的取件订单数。
DROPOFF_COUNT_PER_PLATFORM = 100  # 每个平台抽取的送件订单数。
ACTIVE_REGIONS_PER_PLATFORM = 10  # 每个平台活跃区域数。
SPARSE_SAMPLING_CONCENTRATION = 0.7  # 稀疏需求采样集中度。
MAX_SOURCE_RECORDS = 2_000  # 每平台/切分进入地图匹配的稳定候选池上限。
ARRIVAL_WINDOW_START_S = 8 * 60 * 60  # 统一到达窗口起始秒数。
ARRIVAL_WINDOW_END_S = 9 * 60 * 60  # 统一到达窗口结束秒数（半开区间）。
DATASET_TIMEZONE = "Asia/Shanghai"  # 订单时间戳时区。

# 包裹与车辆
PICKUP_DEADLINE_POLICY = "fixed"  # 取件截止时间生成策略。
PICKUP_DEADLINE_MIN_S = 900  # 取件截止最小秒数。
PICKUP_DEADLINE_MAX_S = 900  # 取件截止最大秒数。
SYNTHETIC_PICKUP_FARE_AMOUNT = 15.0  # synthetic 取件收入。
SYNTHETIC_DROPOFF_FARE_AMOUNT = 0.0  # synthetic 送件收入。
FARE_NORMALIZATION_SCALE = 20.0  # 收益特征尺度 F_max；必须不小于最大单票 fare，避免 LOCAL 边际收益饱和。
SYNTHETIC_CAPACITY_UNITS_PER_PARCEL = 1  # synthetic 包裹容量单位。
VEHICLES_PER_PLATFORM = 10  # 每个平台默认车辆数。
EV_SPEED_KM_PER_S = 0.02  # 车辆行驶速度（千米/秒）。
VEHICLE_CAPACITY = 50  # 单车容量单位上限。
SERVICE_RADIUS_KM = 10.0  # 车辆服务半径（千米）。
DROPOFF_LOAD_TARGET = 50  # 每次站点事务的送件装载容量单位上限。
EV_INITIAL_DISTRIBUTION = "uniform_station"  # 车辆初始分布策略。
EV_STATION_WEIGHTS: tuple[float, ...] = ()  # 加权初始分布的站点权重。
EV_PLATFORM_OVERRIDES = ()  # 平台级完整车队覆盖。

# 路线、贪心与仿真
CANDIDATE_EV_LIMIT = None  # 候选车辆上限；None 为精确全量，正整数启用近似预筛选。
INSERTION_CANDIDATE_LIMIT = None  # 插入位置上限；None 为精确全量，正整数启用近似预筛选。
MIN_LOCAL_NET_UTILITY_AMOUNT = 0.0  # 本地贪心接受的最小净效用。
RELEASE_DEADLINE_SLACK_THRESHOLD_S = 300  # 转交前所需最小截止富余秒数。
PLATFORM_NUM = 4  # 参与仿真的平台数量。
SIMULATION_START_TIME_S = 8 * 60 * 60  # 仿真起始秒数。
SIMULATION_END_TIME_S = ARRIVAL_WINDOW_END_S + PICKUP_DEADLINE_MAX_S  # 仿真结束秒数。
SIMULATION_STEP_SIZE_S = 20  # 全局逻辑时钟步长（秒）。

# 奖励与拍卖
AUCTION_MECHANISM = "paper_baseline"  # 拍卖机制；主流程使用论文反向 Vickrey 基线。
# CROSS 参数化经济合同：成本只用于冻结会计，不参与模糊 offer 的计算。
ECONOMICS_COST_MODEL = "fare_ratio"  # 统一成本模型；LOCAL/CROSS 都按运费比例记账。
EXECUTION_COST_RATIO = 0.30  # 参数化执行成本比例 kappa，C_model = kappa * fare。
ORIGIN_MIN_MARGIN_RATIO = 0.10  # 原平台合作费的最低严格正利润比例。
SERVING_MIN_MARGIN_RATIO = 0.10  # 承接平台的最低严格正利润比例。
ECONOMICS_CONTRACT_VERSION = "reverse-vickrey-v1"  # 反向 Vickrey 净收益合同版本。
OFFER_BASE_RATIO = 0.20  # 模糊合作费 offer 的基础比例。
OFFER_QUALITY_WEIGHT_RATIO = 0.20  # 静态服务质量对 offer 的全局权重。
STATIC_SERVICE_QUALITY = 0.50  # 主模式全平台共享的静态服务质量。
AUCTION_TIE_POLICY = "seeded_rotation"  # 同价候选的可复现轮转规则。
TRAVEL_COST_PER_KM = 0.05  # 每千米行驶成本（调低以保证承接净收益非负）。
WAIT_DELAY_PENALTY_AMOUNT = -0.5  # WAIT 的 batch 级策略延迟惩罚。
LOCAL_CONFLICT_PENALTY_AMOUNT = -1.0  # 本地冲突惩罚。
RELEASE_OPPORTUNITY_PENALTY_AMOUNT = -2.0  # 批次级 RELEASE 机会成本 shaping。
EXPIRY_PENALTY_AMOUNT = -10.0  # 包裹过期惩罚。
TERMINAL_UNSERVED_PENALTY_AMOUNT = -10.0  # 终局未服务惩罚。
DROPOFF_OPERATIONAL_UTILITY_AMOUNT = 0.0  # 送件操作效用。
REWARD_NORMALIZATION_SCALE = 20.0  # 价值学习的奖励归一化尺度。
BASIC_FARE_AMOUNT = 2.0  # 拍卖基础运费。
REVENUE_SHARING_RATIO = 0.7  # 中标平台的收入分成比例。
SHARING_RATE = 0.3  # 反向 Vickrey 报价中的收入分成比例 mu。
BASIC_PAYMENT_AMOUNT = 2.5  # 反向 Vickrey 报价的基础支付 f_b（调高以保证承接净收益非负）。
POTENTIAL_QUALITY_WEIGHT = 0.5  # 潜在服务质量权重。
HISTORICAL_QUALITY_WEIGHT = 0.5  # 历史服务质量权重。
SERVING_QUALITY_WINDOW_SIZE = 100  # 历史服务质量统计窗口。
SERVING_QUALITY_COLD_START = 0.5  # 历史质量冷启动值。

# 隐私、DDQN 与联邦学习
EPSILON_A = 1.0  # 出价差分隐私预算。
POTENTIAL_COMPONENT_SENSITIVITY = 1.0  # 潜在质量分量敏感度。
HISTORICAL_COMPONENT_SENSITIVITY = 1.0  # 历史质量分量敏感度。
PAPER_REPRODUCTION_MODE = False  # 是否启用旧版论文的隐私复现实验模式。
LSH_HASH_COUNT = 8  # 位置 LSH 哈希次数。
LSH_BUCKET_WIDTH = 0.02  # 位置 LSH 桶宽。
LOCATION_LANDMARK_COUNT = REGION_COUNT  # 位置嵌入地标数，必须与全局 Region 数一致。
LOCATION_OBFUSCATION_TIME_THRESHOLD_S = 120  # 位置模糊化时间阈值（秒）。
DP_RNG_PROVIDER_NAME = "runtime-private"  # 运行时 DP 随机源名称。
LOCAL_FEATURE_DIM = 6  # 私有 DDQN 本地特征：时间、收益、紧迫度、局部平均紧迫度、资源压力、最佳 LOCAL 边际净收益。
RELEASE_HISTORY_DIM = 0  # RELEASE 历史仅用于审计和联邦标签，不输入 DDQN。
RELEASE_HISTORY_WINDOW_SIZE = 100  # RELEASE 历史窗口长度。
FEDERATED_EMBEDDING_DIM = 1  # 联邦跨平台价值标量维度。
DDQN_HIDDEN_DIMS = (64, 64)  # DDQN 隐藏层维度。
DDQN_GAMMA = 0.95  # 每个物理仿真步的折扣；同一决策帧内的顺序 item 不额外折扣。
DDQN_LEARNING_RATE = 0.001  # DDQN 学习率。
DDQN_BATCH_SIZE = 64  # 每次 DDQN 更新均匀采样的已完成物理批次数。
REPLAY_CAPACITY = 100_000  # 每个平台保留的已完成物理批次数上限。
WARMUP_TRANSITIONS = 1_000  # 开始训练前至少积累的已完成物理批次数。
EPSILON_START = 1.0  # epsilon-greedy 初始探索率。
EPSILON_END = 0.05  # epsilon-greedy 最终探索率。
EPSILON_SCHEDULE_UNIT = "nonempty_batch"  # 主模式按非空物理决策批次推进探索时钟。
EPSILON_DECAY_BATCHES = 35_000  # epsilon 衰减的非空物理决策批次数（约 200 episode 到下限）。
WAIT_OPTIMISTIC_PRIOR_ENABLED = True
WAIT_OPTIMISTIC_PRIOR_START_WEIGHT = 1.0
WAIT_OPTIMISTIC_PRIOR_END_WEIGHT = 0.0
WAIT_OPTIMISTIC_PRIOR_DECAY_BATCHES = 15_000
WAIT_OPTIMISTIC_PRIOR_COST_AMOUNT = 0.5
WAIT_OPTIMISTIC_PRIOR_COLD_START_AMOUNT = 12.0  # cold-start 锚点上限，保持在原始收益单位。
WAIT_OPTIMISTIC_PRIOR_LOCAL_REFERENCE_EMA_ALPHA = 0.1
TARGET_SYNC_INTERVAL_STEPS = 500  # 目标网络同步间隔步数。
GRADIENT_CLIP_NORM = 5.0  # 梯度裁剪范数上限。
MAX_REPLAY_VERSION_AGE = 2  # 可训练回放的联邦版本最大滞后。
FEDERATED_ENABLED = True  # 是否启用联邦学习。
SECURE_AGGREGATION_ENABLED = False  # 是否启用安全聚合；论文主流程默认使用清文 FedAvg。
PARTICIPANT_PLATFORM_IDS = ("P1", "P2", "P3", "P4")  # 联邦参与平台 ID。
ROUND_INTERVAL_EPISODES = 10  # 联邦轮次间隔 episode 数。
LOCAL_EPOCHS = 1  # 每轮联邦本地训练 epoch 数。
SHARED_INPUT_DIM = 4  # 联邦共享模型输入维度；粗粒度区域、时间、收益和紧迫度。
SHARED_HIDDEN_DIMS = (64,)  # 联邦共享模型隐藏层维度。
SHARED_EMBEDDING_DIM = 1  # 联邦共享模型输出的跨平台价值标量维度。
AUTHORIZED_TIME_BUCKET_SIZE_S = 300  # 跨平台授权时间桶大小（秒）。
FEDERATED_LEARNING_RATE = 0.001  # 联邦共享模型学习率。
FUSION_BETA = 1.0  # 联邦知识融合系数 beta。
FUSION_DELTA = 2.0  # 联邦知识融合系数 delta。
SECURE_MIN_CONTRIBUTORS = 2  # 安全聚合最少贡献平台数。
SECURE_QUANTIZATION_SCALE = 1_000_000_000  # 安全聚合定点量化尺度。
PAIRWISE_MASK_PROVIDER_NAME = "runtime-client-private"  # 运行时成对掩码提供器名称。

# 训练与终端进度
MASTER_SEED = 20260717  # 总随机种子。
RANDOM_MODE = "research_reproducible"  # 运行时随机源；研究实验默认可复现。
FLTA_MODE = "region_non_dp_fl_clear"  # 主流程：区域公开、出价无 DP、清文联邦聚合。
TOTAL_EPISODES = 500  # 总训练 episode 数。
MAX_STEPS_PER_EPISODE = None  # 每个 episode 的可选最大步数。
CHECKPOINT_INTERVAL_EPISODES = 50  # 检查点保存间隔。
EVALUATION_INTERVAL_EPISODES = 50  # 验证评估间隔。
EVALUATION_SEED_INDICES = (0, 1, 2)  # 每个 checkpoint 共用的固定验证场景面板。
TRAINING_DEVICE = "cuda"  # 训练设备。
TENSORBOARD_ENABLED = True  # 是否记录 TensorBoard 指标。
TENSORBOARD_FLUSH_SECS = 10  # TensorBoard 刷盘间隔（秒）。
PLOT_ENABLED = True  # 是否输出训练/评估 CSV 与 PNG 曲线。
PLOT_SMOOTHING_WINDOW = 10  # 曲线移动平均和真实波动阴影窗口。
CPU_WORKERS = 4  # 数据与训练 CPU 工作线程数。
TORCH_CPU_THREADS = 1  # Torch CPU 计算线程数。
TORCH_INTEROP_THREADS = 1  # Torch 算子间并行线程数。
PROGRESS_ENABLED = True  # 是否显示终端进度。
PROGRESS_MIN_INTERVAL_S = 0.2  # 进度刷新最小间隔（秒）。
