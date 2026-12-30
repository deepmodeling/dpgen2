import unittest
from copy import (
    deepcopy,
)
from tempfile import (
    TemporaryDirectory,
)
from unittest.mock import (
    patch,
)

from dflow import config as dflow_config

from dpgen2.fp.vasp import (
    PrepVasp,
    RunVasp,
)
from dpgen2.op.caly_evo_step_merge import (
    CalyEvoStepMerge,
)
from dpgen2.op.prep_caly_input import (
    PrepCalyInput,
)
from dpgen2.op.prep_caly_model_devi import (
    PrepCalyModelDevi,
)
from dpgen2.op.prep_dp_train import (
    PrepDPTrain,
)
from dpgen2.op.prep_lmp import (
    PrepLmp,
)
from dpgen2.op.run_caly_model_devi import (
    RunCalyModelDevi,
)
from dpgen2.op.run_dp_train import (
    RunDPTrain,
)
from dpgen2.op.run_lmp import (
    RunLmp,
)
from dpgen2.superop import (
    PrepRunCaly,
    PrepRunDPTrain,
    PrepRunFp,
    PrepRunLmp,
)
from dpgen2.utils.step_config import normalize as normalize_step_dict


class TestNonSlicedPrepStepConfig(unittest.TestCase):
    def setUp(self):
        artifact_dir = TemporaryDirectory()
        self.addCleanup(artifact_dir.cleanup)
        config = patch.dict(
            dflow_config,
            mode="debug",
            debug_s3=False,
            debug_artifact_dir=artifact_dir.name,
        )
        config.start()
        self.addCleanup(config.stop)

    def test_prep_steps_ignore_slice_options(self):
        workflows = (
            (PrepRunDPTrain, (PrepDPTrain, RunDPTrain), "prep-train", {}),
            (PrepRunLmp, (PrepLmp, RunLmp), "prep-lmp", {}),
            (PrepRunFp, (PrepVasp, RunVasp), "prep-fp", {}),
            (
                PrepRunCaly,
                (PrepCalyInput, CalyEvoStepMerge, PrepCalyModelDevi, RunCalyModelDevi),
                "prep-caly-input",
                {"expl_mode": "merge"},
            ),
        )
        for build, ops, name, kwargs in workflows:
            for option, value in (
                ("template_slice_config", {"group_size": 2}),
                ("continue_on_num_success", 1),
                ("continue_on_success_ratio", 0.75),
            ):
                with self.subTest(step=name, option=option):
                    config = normalize_step_dict(
                        {option: value, "continue_on_failed": True, "parallelism": 3}
                    )
                    original = deepcopy(config)
                    workflow = build(
                        "prep-run-test", *ops, prep_config=config, **kwargs
                    )
                    prep = next(step for step in workflow.steps if step.name == name)
                    self.assertTrue(prep.continue_on_failed)
                    self.assertEqual(prep.parallelism, 3)
                    self.assertIsNone(prep.continue_on_num_success)
                    self.assertIsNone(prep.continue_on_success_ratio)
                    self.assertIsNone(prep.check_step)
                    self.assertEqual(config, original)


if __name__ == "__main__":
    unittest.main()
