# pc_on_sachs.py
import numpy as np
from sklearn.preprocessing import StandardScaler
from causallearn.utils.Dataset import load_dataset        # load example datasets
from causallearn.search.ConstraintBased.PC import pc       # PC algorithm
from causallearn.utils.GraphUtils import GraphUtils        # for saving/visualizing

# 1) load the (internal) Sachs dataset shipped with causal-learn
data, labels = load_dataset("sachs")   # data: np.array (n_samples, n_features)
print("data shape:", data.shape)       # expect ~ (7000+, 11)

# 2) simple preprocessing (common for Sachs)
#    many authors log-transform then standardize; adjust if you want raw values
data = np.log1p(data)                  # handle skew
data = StandardScaler().fit_transform(data)

# 3) run PC (default independence test = FisherZ)
#    tune `alpha` (0.05, 0.01, 0.005...) and `stable`/`uc_rule` as needed
cg = pc(data, alpha=0.01, indep_test="fisherz", stable=True, show_progress=True)

# 4) visualize / save result (requires pydot + graphviz)
cg.draw_pydot_graph(labels=labels)     # pops a window or saves an image if graphviz configured
p = GraphUtils.to_pydot(cg.G, labels=labels)
p.write_png("sachs_pc.png")
print("Saved sachs_pc.png")
