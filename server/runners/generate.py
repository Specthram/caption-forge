"""Job body for the Caption tab's "Generate all captions" batch."""

import random

from server.jobs import Progress
from src import sqlite_store as store
from src import (
    captioner,
    loader,
    model_profiles,
    settings,
    siglip_grounding,
    storage,
)
from src.constants import DEFAULT_VIDEO_PROMPT
from src.media import is_video_file


def _resolve_seed(seed) -> int:
    """Return a concrete seed (a random one when the request left it out).

    ``-1`` (the seed field's dice) is also "random each run": one concrete
    seed is drawn here so the whole batch still shares it.
    """
    if seed is None or int(seed) == -1:
        return random.randint(0, 2**31 - 1)
    return int(seed)


def _ensure_profile_loaded(profile_id, progress: Progress):
    """Swap the captioner profile into VRAM when needed; return it.

    None when the job carries no profile (legacy request: use whatever is
    loaded). A profile already resident is kept; anything else — nothing
    loaded, or a different profile — is lazy-swapped in, mirroring the
    Load-model button.
    """
    if profile_id is None:
        return None
    profile = model_profiles.get_profile(profile_id)
    if profile is None:
        raise ValueError(f"unknown model profile {profile_id}")
    if model_profiles.get_loaded_id() == profile_id:
        return profile
    cfg = model_profiles.load_cfg(profile)
    if cfg is None:
        raise ValueError(f"profile {profile['name']!r} has no weights file")
    if loader.is_model_loaded():
        progress(sub=f"swapping to {profile['name']}…")
        for status, _loaded in loader.unload_model():
            progress(sub=status)
        model_profiles.set_loaded_id(None)
    for status, _loaded in loader.load_model(cfg):
        progress(sub=status)
    if not loader.is_model_loaded():
        raise RuntimeError(
            f"could not load profile {profile['name']!r}: "
            f"{loader.last_status}"
        )
    model_profiles.set_loaded_id(profile_id)
    return profile


def _revision_message(profile) -> str:
    """Return the revision message a batch-generated caption carries.

    Names the captioner the text came out of, so the versions overlay can
    tell two generations apart ("batch · qwen3-vl-8b") without storing
    the whole request.
    """
    name = (profile or {}).get("name") or "vlm"
    return f"batch · {name}"


def generate_body(params):
    """Return a job body captioning every requested media in a dataset.

    ``params`` is a :class:`server.schemas.GenerateBody`. Each media is
    captioned with the loaded VLM (video vs image dispatch), the result is
    saved as a new revision, and — when requested — the integrity heuristics
    run on it (``review_after``). With ``ground_after``, a SigLIP grounding
    pass then scores every fresh caption in one go (see :func:`_ground_all`).
    Progress is reported per media.
    """

    def run(progress: Progress) -> dict:
        dataset_ref = params.dataset_id
        caption_type = params.caption_type
        keys = params.media_ids
        if keys is None:
            keys = [
                int(item["key"]) for item in storage.list_media(dataset_ref)
            ]
        excluded = set(params.exclude_ids or [])
        keys = [key for key in keys if int(key) not in excluded]
        if not params.recaption:
            # Only fill the blanks: drop media whose caption already has
            # content (one bulk query, not one read per media).
            texts = storage.read_captions_bulk(
                dataset_ref, [str(key) for key in keys], caption_type
            )
            keys = [key for key in keys if not texts.get(str(key), "").strip()]
        total = len(keys)
        progress(total=total, done=0, sub=f"0 / {total}")
        profile = _ensure_profile_loaded(params.profile_id, progress)
        seed = _resolve_seed(params.seed)
        for index, key in enumerate(keys, start=1):
            key = str(key)
            path = storage.media_path(dataset_ref, key)
            if path:
                segment = store.clip_spec(int(key))
                text = _caption_one(path, params, seed, profile, segment)
                storage.write_caption(
                    dataset_ref,
                    key,
                    caption_type,
                    text,
                    source="vlm",
                    message=_revision_message(profile),
                )
                if params.review_after:
                    storage.run_integrity_review(
                        dataset_ref, key, caption_type
                    )
            progress(done=index, sub=f"{index} / {total}")
        grounded = 0
        if params.ground_after:
            grounded = _ground_all(progress, dataset_ref, keys, caption_type)
        findings = 0
        if params.review_after:
            findings = _review_all(progress, params, keys)
        if params.unload_after and loader.is_model_loaded():
            progress(sub="freeing the model…")
            for status, _done in loader.unload_model():
                progress(sub=status)
        return {"done": total, "grounded": grounded, "findings": findings}

    return run


def _review_all(progress: Progress, params, keys) -> int:
    """Run the rule-based review over the freshly generated captions.

    Chains the Review sub-tab's judge pass at the end of a generation (the
    "Review after generation" toggle): the captioner has been freed by the
    grounding pass (or is swapped out here), the judge is loaded for the run
    and freed after, and every proposal lands as a *pending* finding — nothing
    is applied without the human. Reuses the review job body so the det / text
    / vision passes and the merge rule stay in one place.
    """
    # pylint: disable=import-outside-toplevel
    from server.runners.review_run import review_run_body
    from server.schemas import ReviewRunBody

    # The rules belong to the prompt preset these captions were just written
    # with, so the run is scoped to the captioner profile's own preset — not
    # to whichever one the panel has since moved to.
    profile = (
        model_profiles.get_profile(params.profile_id)
        if params.profile_id is not None
        else None
    )
    body = ReviewRunBody(
        dataset_id=params.dataset_id,
        caption_type=params.caption_type,
        model_type=(profile or {}).get("type", ""),
        preset_title=(profile or {}).get("prompt", ""),
        media_ids=[int(key) for key in keys],
        judge_profile_id=params.review_judge_profile_id,
        scope="all",
        seed=params.seed,
    )
    result = review_run_body(body)(progress)
    return result.get("findings", 0)


def _caption_one(
    path: str, params, seed: int, profile: dict | None, segment=None
) -> str:
    """Caption one media file (video vs image dispatch).

    Generation params — temperature, thinking, token budget, image size and
    the top-p / top-k sampling — come from the captioner ``profile`` when the
    job carries one, else from the request's legacy fields. The prompt is
    routed by media type — the active preset ships both, and a photo gets
    ``prompt`` where a clip gets ``video_prompt`` — and a video's frame
    sampling comes from the profile (the image resolution is image-only).

    ``segment`` is set when the media is a *video alias*: its path is the
    whole source video, so without the segment the caption would describe
    footage the alias does not contain.
    """
    temperature = profile["temp"] if profile else params.temperature
    think_mode = profile["think"] if profile else params.think_mode
    top_p = profile.get("top_p") if profile else None
    top_k = profile.get("top_k") if profile else None
    if is_video_file(path):
        return captioner.generate_captions_for_video(
            path,
            params.video_prompt.strip() or DEFAULT_VIDEO_PROMPT,
            temperature,
            seed,
            think_mode=think_mode,
            segment=segment,
            sampling=captioner.sampling_from_profile(profile),
            top_p=top_p,
            top_k=top_k,
        )
    return captioner.generate_caption(
        path,
        params.prompt,
        temperature,
        seed,
        think_mode=think_mode,
        max_new_tokens=profile["max_tok"] if profile else None,
        image_size=profile["img_res"] if profile else None,
        top_p=top_p,
        top_k=top_k,
    )


def _ground_all(progress: Progress, dataset_ref, keys, caption_type: str):
    """Ground every freshly written caption; return how many were scored.

    Two phases, like :func:`server.runners.grounding.ground_dataset_body`:
    the VLM still loaded from the captioning pass decomposes each caption
    into claims, then SigLIP is loaded *once* to score the whole batch and
    unloaded in a ``finally``. Doing it per media would pay for the
    checkpoint on every image.
    """
    total = len(keys)
    extracted = []
    for index, key in enumerate(keys, start=1):
        extraction = storage.extract_caption_claims(
            dataset_ref, str(key), caption_type
        )
        if extraction["status"] == "ok":
            extracted.append(extraction)
        progress(sub=f"claims {index} / {total}")
    if not extracted:
        return 0
    # The VLM (still loaded from captioning) has produced every claim; free it
    # before SigLIP loads so the two never share VRAM and OOM the GPU.
    for status, _loaded in loader.unload_model():
        progress(sub=status)
    try:
        model_id = siglip_grounding.load_model(
            settings.get_grounding_model_size(),
            settings.get_grounding_resolution(),
        )
        for index, extraction in enumerate(extracted, start=1):
            storage.score_caption_claims(
                extraction["path"],
                extraction["revision_id"],
                extraction["claims"],
                model_id,
            )
            progress(sub=f"grounding {index} / {len(extracted)}")
    finally:
        siglip_grounding.unload_model()
    return len(extracted)
