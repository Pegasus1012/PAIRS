from pathlib import Path
import numpy as np
from pairs.inference import ResponseAdapter

root=Path(__file__).resolve().parents[1]
path=root/'data/pusht/repeat_0/collection/comp_p00/pusht/comp_p00.npz'
with np.load(path,allow_pickle=False) as z:
    context=z['episode_response_contexts'][z['episode_response_context_ready'].astype(bool)]
model=ResponseAdapter(root/'examples/pusht_paired_seed0.pt')
prediction=model.predict(context)
print(f'{len(prediction)} real archived contexts; first five corrections (degrees): {prediction[:5].tolist()}')
