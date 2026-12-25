#!/usr/bin/env python3

from __future__ import annotations

import sys

from downstream_text_auc_one_se_debiased_cka_o1_separate_data_search import main


if __name__ == "__main__":
    if any(
        argument == "--projection-centering"
        or argument.startswith("--projection-centering=")
        for argument in sys.argv[1:]
    ):
        raise SystemExit(
            "This entry point fixes --projection-centering=text; do not pass "
            "--projection-centering explicitly."
        )
    sys.argv.extend(("--projection-centering", "text"))
    main()
