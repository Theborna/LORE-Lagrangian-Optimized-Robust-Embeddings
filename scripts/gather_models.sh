find /YOUR_ROOT_PATH/checkpoints/final/ViT-B-32-imagenet100 -type f -name "final.pt" -exec sh -c 'cp "$1" "${1%/checkpoints/final.pt}_$(basename $(dirname $(dirname "$1")
)).pt"' _ {} \;

mv /YOUR_ROOT_PATH/checkpoints/final/ViT-B-32-imagenet100/*.pt /YOUR_ROOT_PATH/checkpoints/final/ViT-B-32-imagenet100/models

for file in /YOUR_ROOT_PATH/ch
eckpoints/final/ViT-B-32-imagenet100/models/*
do                                                               
    echo "$file"
don