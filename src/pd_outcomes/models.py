from catboost import CatBoostClassifier
from catboost.utils import get_gpu_device_count
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF, ConstantKernel
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PowerTransformer
from sklearn.svm import SVC
from xgboost import XGBClassifier

GPU_MODELS = {"xgboost", "catboost", "ensemble"}
GPU_WORTHWHILE_ROWS = 20_000
GPU_MEMORY_SHARE = 0.4

GRIDS = {
    "logistic": {"model__alpha": [5, 20, 50, 100, 300]},
    "gaussian_process": {},
    "svm": {"model__estimator__C": [0.1, 0.5, 2]},
    "random_forest": {"model__min_samples_leaf": [3, 5, 10]},
    "xgboost": {"model__max_depth": [1, 2, 3], "model__reg_lambda": [1, 10]},
    "catboost": {"model__depth": [2, 4], "model__l2_leaf_reg": [3, 10]},
    "ensemble": {},
}


class SingleThreadCatBoost(CatBoostClassifier):
    """CatBoost predicts on every core unless told otherwise on each call."""

    def predict_proba(self, X, **options):
        return super().predict_proba(X, **{"thread_count": 1, **options})


def resolve_device(requested, model, rows):
    """Turn auto, cpu, cuda or cuda:N into the device a model should train on."""
    if requested == "cpu" or model not in GPU_MODELS:
        return "cpu"
    if requested == "auto":
        return "cuda:0" if rows >= GPU_WORTHWHILE_ROWS and get_gpu_device_count() else "cpu"
    index, visible = int(requested.partition(":")[2] or 0), get_gpu_device_count()
    if index >= visible:
        raise ValueError(f"{requested} requested, but {visible} CUDA devices are visible")
    return f"cuda:{index}"


def build_classifier(name, device, seed):
    if name == "logistic":
        return LogisticRegression(alpha=20, max_iter=3000)
    if name == "gaussian_process":
        return GaussianProcessClassifier(ConstantKernel(1.0) * RBF(10.0), random_state=seed)
    if name == "svm":
        svc = SVC(gamma=0.01, class_weight="balanced", random_state=seed)
        return CalibratedClassifierCV(svc, ensemble=False)
    if name == "random_forest":
        return RandomForestClassifier(300, random_state=seed)
    if name == "xgboost":
        return XGBClassifier(
            n_estimators=200, max_depth=2, learning_rate=0.03, subsample=0.8,
            colsample_bytree=0.8, device=device, n_jobs=1, random_state=seed, verbosity=0,
        )
    if name == "catboost":
        hardware = {"thread_count": 1}
        if device != "cpu":
            hardware = {"task_type": "GPU", "devices": device.partition(":")[2],
                        "gpu_ram_part": GPU_MEMORY_SHARE}
        return SingleThreadCatBoost(
            iterations=200, depth=4, learning_rate=0.03, random_seed=seed, verbose=0,
            allow_writing_files=False, **hardware,
        )
    if name == "ensemble":
        members = ("logistic", "gaussian_process", "catboost")
        return VotingClassifier([(member, build_classifier(member, device, seed))
                                 for member in members], voting="soft")
    raise ValueError(f"Unknown model {name!r}, choose from {list(GRIDS)}")


def build_imputer(name, seed):
    if name == "median":
        return SimpleImputer(strategy="median", keep_empty_features=True)
    if name == "knn":
        return KNNImputer(keep_empty_features=True)
    return IterativeImputer(random_state=seed, keep_empty_features=True)


def build_pipeline(model, numeric, binary, *, device="cpu", imputer="median", smote=False,
                   seed=42):
    preprocess = ColumnTransformer([
        ("numeric", make_pipeline(PowerTransformer(), build_imputer(imputer, seed)), numeric),
        ("binary", SimpleImputer(strategy="most_frequent", keep_empty_features=True), binary),
    ], verbose_feature_names_out=False)
    steps = [("preprocess", preprocess), ("model", build_classifier(model, device, seed))]
    if smote:
        categorical = list(range(len(numeric), len(numeric) + len(binary)))
        steps.insert(1, ("smote", SMOTENC(categorical, random_state=seed)))
    return Pipeline(steps)
