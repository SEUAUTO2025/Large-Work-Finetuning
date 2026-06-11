from scripts.image_unique_batch_sampler import UniqueImageBatchSampler


def test_unique_image_batch_sampler_keeps_each_batch_image_unique():
    image_ids = [1, 1, 1, 2, 2, 3, 3]
    sampler = UniqueImageBatchSampler(image_ids=image_ids, batch_size=3, seed=20260601, caption_rounds=3)

    batches = list(sampler)

    assert len(batches) == 3
    for batch in batches:
        batch_image_ids = [image_ids[index] for index in batch]
        assert len(batch_image_ids) == len(set(batch_image_ids))
    assert {0, 1, 2}.issubset({index for batch in batches for index in batch})
    assert {3, 4}.issubset({index for batch in batches for index in batch})
    assert {5, 6}.issubset({index for batch in batches for index in batch})


def test_unique_image_batch_sampler_is_reproducible_with_seed():
    image_ids = [1, 1, 2, 2, 3, 3]

    first = list(UniqueImageBatchSampler(image_ids=image_ids, batch_size=2, seed=20260601, caption_rounds=2))
    second = list(UniqueImageBatchSampler(image_ids=image_ids, batch_size=2, seed=20260601, caption_rounds=2))

    assert first == second
