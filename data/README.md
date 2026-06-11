# Dataset Directory

Put COCO data here. The training workflow expects this layout:

```text
data/coco/
  train2017/
    000000000009.jpg
    ...
  val2017/
    000000000139.jpg
    ...
  annotations/
    instances_train2017.json
    instances_val2017.json
```

Download links:

- train2017 images: http://images.cocodataset.org/zips/train2017.zip
- val2017 images: http://images.cocodataset.org/zips/val2017.zip
- annotations: http://images.cocodataset.org/annotations/annotations_trainval2017.zip

Do not commit dataset files.

