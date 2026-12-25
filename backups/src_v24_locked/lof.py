"""So sánh mật độ lân cận của sản phẩm mới với tập sản phẩm đạt."""
from sklearn.decomposition import PCA
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from src.preprocessing import SEED


def candidates():
    for neighbors in (15, 35):
        model = make_pipeline(
            StandardScaler(), PCA(n_components=8, svd_solver="randomized", random_state=SEED),
            LocalOutlierFactor(n_neighbors=neighbors, novelty=True, algorithm="kd_tree", n_jobs=1),
        )
        yield {"n_neighbors": neighbors, "pca_components": 8}, model
