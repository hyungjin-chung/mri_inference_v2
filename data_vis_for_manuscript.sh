#!/bin/bash

# strings=(
#     "nonspecific white matter lesion" 
#     "posttreatment change" 
#     "craniotomy" 
#     "mass" 
#     "nonspecific lesion" 
#     "edema" 
#     "possible artifact" 
#     "enlarged ventricles" 
#     "dural thickening" 
#     "encephalomalacia" 
#     "resection cavity" 
# )

strings=(
    "edema" 
)

for item in "${strings[@]}"; do
    echo ${item}
    python data_vis_for_manuscript.py \
        --pathology "${item}"
done