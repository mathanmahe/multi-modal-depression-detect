"""
# Author: 
# Modified: 
# ---------------------------------------
# Description: arguments and configurations
"""

import os.path as osp
import os
import json
import torch
import logging
import datetime
from functools import cached_property
from dataclasses import dataclass, field
from .utils.data import entity_to_bio_labels
from .utils.io import prettify_json

logger = logging.getLogger(__name__)


@dataclass
class Arguments:
    """
    Arguments regarding the training of Neural hidden Markov Model
    """

    # --- student arguments ---
    name: str = field(default=None, metadata={"help": "name of the developer model", "nargs": "+"})
    gtid: str = field(default=None, metadata={"help": "ID of the developer"})

    # --- manage directories and IO ---
    # Paths to baseline and LLM model prediction files
    # Ensembling method
    ensemble_method: str = field(
        default='logistic_regression',
        metadata={
            "help": "Ensembling method to use",
            "choices": ['logistic_regression', 'weighted_sum']
        }
    )

    baseline_data_dir: str = field(
        default="../baseline-edaic-modality-ablation",
        metadata={"help": "Directory containing baseline model prediction files"}
    )
    llm_data_dir: str = field(
        default="../transcript_classifier/outputs",
        metadata={"help": "Directory containing LLM model prediction files"}
    )
    baseline_valid_file: str = field(
        default="baseline_valid.json",
        metadata={"help": "Baseline model validation predictions file"}
    )
    baseline_test_file: str = field(
        default="baseline_test.json",
        metadata={"help": "Baseline model test predictions file"}
    )
    llm_valid_file: str = field(
        default="llm_valid.json",
        metadata={"help": "LLM model validation predictions file"}
    )
    llm_test_file: str = field(
        default="llm_test.json",
        metadata={"help": "LLM model test predictions file"}
    )
   
    log_path: str = field(
        default=None,
        metadata={"help": "Path to log directory"},
    )
    output_dir: str = field(
        default=None,
        metadata={"help": "Directory to save outputs for the experiment"}
    )
    resume_from_checkpoint: bool = field(
        default=False,
        metadata={"help": "Resume training from the last saved checkpoint"}
    )
    
    # --- training arguments ---
    do_train: bool = field(
        default=True,
        metadata={"help": "Whether to perform training before evaluation"}
    )

    seed: int = field(default=42, metadata={"help": "random seed"})

    # --- device arguments ---
    no_mps: bool = field(default=False, metadata={"help": "Disable MPS even when it is available"})
    no_cuda: bool = field(default=False, metadata={"help": "Disable CUDA even when it is available"})

    def __post_init__(self):

        # file = osp.join(self.baseline_data_dir, self.baseline_valid_file)
        
        # assert osp.isfile(osp.join(self.baseline_data_dir, self.baseline_valid_file)), f"Training file does not exist!"

        if isinstance(self.name, list):
            self.name = " ".join(self.name)

        if self.output_dir is None:
            # Generate a default output directory name based on key parameters
            self.output_dir = self.generate_output_dir_name()
        
        if self.log_path is None:
            self.log_path = osp.join(self.output_dir, "log/record.log")

    @cached_property
    def device(self) -> str:
        """
        The device used by this process.
        """
        # if not self.no_cuda and torch.cuda.is_available():
        #     device = "cuda"
        # else:
        #     device = "cpu"

        if not self.no_cuda and torch.cuda.is_available():
            device = 'cuda'
            print("Using CUDA device.")
        elif torch.backends.mps.is_available():
            device = 'mps'
            print("Using MPS device.")
        else:
            device = 'cpu'
            print("Using CPU device.")

        return device
    
    def generate_output_dir_name(self):
        """
        Generate a descriptive output directory name based on experiment parameters.
        """
        timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        dir_name = f"method_{self.ensemble_method}_{timestamp}"
   
        return os.path.join("./outputs", dir_name)


@dataclass
class Config(Arguments):
    # entity_types = None
    # bio_label_types = None

    # # --- properties ---
    # @property
    # def n_ents(self):
    #     return len(self.entity_types)

    # @property
    # def n_lbs(self):
    #     return len(self.bio_label_types)


    def from_args(self, args):
        """
        Initialize configuration from arguments

        Parameters
        ----------
        args: arguments (parent class)

        Returns
        -------
        self (type: BertConfig)
        """
        arg_elements = {
            attr: getattr(args, attr)
            for attr in dir(args)
            if not callable(getattr(args, attr)) and not attr.startswith("__") and not attr.startswith("_")
        }
        for attr, value in arg_elements.items():
            try:
                setattr(self, attr, value)
            except AttributeError:
                pass
        return self

    def log(self):
        """
        Log all configurations
        """
        elements = {
            attr: getattr(self, attr)
            for attr in dir(self)
            if not callable(getattr(self, attr)) and not (attr.startswith("__") or attr.startswith("_"))
        }
        logger.info(f"Configurations:\n{prettify_json(json.dumps(elements, indent=2), collapse_level=2)}")

        return self
