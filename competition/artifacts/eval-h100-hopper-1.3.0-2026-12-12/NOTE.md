# The eval in Halo 1.3.0's Hopper image, 3 seeds, one H100 (2026-12-12)

`HALO_IMAGE=hopper-1.3.0 uvx --with huggingface_hub modal run occupations/train/reproduce_modal.py --no-check --seeds 0,1,2`
ran `occupations/reproduce.py score` six times, each launch on its own: the base and System One, seeds 0, 1 and 2.
Every launch gave the same accuracies (0.5577 and 0.7385 over all 37,145 test questions); the seed moves only the
intervals. From launch to exit, model load included: 159.8 to 165.1 s, and 226.1 s for the first launch, which
also downloaded the base model from the Hub.

The image was `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, the release of base_commit: the container's
transformers is 5.24.1, the version Halo 1.3.0 pins (1.3.1 pins 5.26.0). `summary.json` says `"image":
"hopper-1.3.1"` because the script read the tag from an environment variable set only on the launching machine;
fixed afterwards. System One was read from a copy of its Hub files, because the repositories were still private.
