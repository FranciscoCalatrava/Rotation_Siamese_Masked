

from pathlib import Path
import sys
current_dir = Path(__file__).parent.parent.parent# Go up to RotationContrastive root
print(current_dir)
sys.path.append(str(current_dir))

from Experiment10.dataloaders.PAMAP2 import PAMAP2
from Experiment10.dataloaders.MHEALTH import MHEALTH
from Experiment10.dataloaders.REALDISP import REALDISP
import os
import numpy as np
import torch
import torch.nn as nn
import os
import pickle
import hashlib
import json

class GetDataset():
    """Class to obtain dataset and dataloaders for training and evaluation."""
    def __init__(self, dataset_name, data_path, training_participants, validation_participants, test_participants):
        self.dataset_name = dataset_name
        self.data_path = data_path
        self.training_participants = training_participants
        self.validation_participants = validation_participants
        self.test_participants = test_participants


    def get_dataset(self):
        """Obtain dataset and dataloaders."""
        if self.dataset_name == 'PAMAP2':
            dataset = PAMAP2(
                train=self.training_participants,
                validation=self.validation_participants,
                test=self.test_participants,
                current_directory=self.data_path
            )
        elif self.dataset_name == 'MHEALTH':
            dataset = MHEALTH(
                train=self.training_participants,
                validation=self.validation_participants,
                test=self.test_participants,
                current_directory=self.data_path
            )
        elif self.dataset_name == 'REALDISP':
            
            dataset = REALDISP(
                train=self.training_participants,
                validation=self.validation_participants,
                test=self.test_participants,
                current_directory=self.data_path
            )
        elif self.dataset_name == 'WEAR':
            from Experiment10.dataloaders.WEAR import WEAR
            dataset = WEAR(
                train=self.training_participants,
                validation=self.validation_participants,
                test=self.test_participants,
                current_directory=self.data_path
            )
        else:
            raise ValueError(f"Dataset {self.dataset_name} not recognized.")
        

        dataset.get_datasets()
        dataset.preprocessing()
        dataset.normalize()
        dataset.data_segmentation()
        dataset.prepare_dataset()
        
        return dataset
    


import random
from typing import List, Sequence, Tuple, Any

class GetLOSOsplit:
    def __init__(
        self,
        name_datastet: str,
        test_group_size: int = 1,
        shuffle: bool = False,
        seed: int = None,
        drop_last_incomplete: bool = False,
    ):
        """
        Parameters
        ----------
        dataset : object
            Must implement `get_participants()` and `get_loso_split(test_participants)`.
            `get_loso_split(test_participants)` should accept either:
                - a single participant id, or
                - a list of participant ids
              and return (train_data, val_data, test_data).
        test_group_size : int, default=1
            Number of participants in the test set per fold.
            1 => classic LOSO, >1 => grouped LOSO.
        shuffle : bool, default=False
            Whether to shuffle the participants before creating groups.
        seed : int, default=None
            Random seed used when shuffle=True.
        drop_last_incomplete : bool, default=False
            If True, discard the last group when its size < test_group_size.
            If False, keep it as a smaller test group.
        """
        self.dataset_name = name_datastet
        self.test_group_size = max(1, test_group_size)
        self.shuffle = shuffle
        self.seed = seed
        self.drop_last_incomplete = drop_last_incomplete

    def _make_test_groups(self, participants: Sequence[Any]) -> List[List[Any]]:
        """
        Create test groups of participants.

        Example with 8 participants and test_group_size=2 (no shuffle):
            participants = [1,2,3,4,5,6,7,8]
            -> [[1,2], [3,4], [5,6], [7,8]]
        """
        participants = list(participants)

        if self.shuffle:
            rng = random.Random(self.seed)
            rng.shuffle(participants)

        groups = []
        k = self.test_group_size

        for i in range(0, len(participants), k):
            group = participants[i:i + k]
            if len(group) < k and self.drop_last_incomplete:
                # skip last incomplete group if requested
                break
            groups.append(group)

        return groups
    
    def get_participants(self) -> List[Any]:
        """Get the list of participants from the dataset."""
        if self.dataset_name == "PAMAP2":
            participants = range(1,9)
        elif self.dataset_name == "MHEALTH":
            participants = range(1,11)
        elif self.dataset_name == "REALDISP":
            participants = range(1,18)
        elif self.dataset_name == "WEAR":
            participants = range(0,22)
        else:
            raise ValueError(f"Dataset {self.dataset_name} not recognized.")
        return participants

    def get_splits(self) -> List[Tuple[List[Any], Any, Any, Any]]:
        """
        Implement LOSO: always use the same participant as validation unless it is in the test group. The rest are for training.
        Returns
        -------
        loso_splits : list of tuples
            Each element is:
                (test_participants, train_data, val_data, test_data)
        """
        participants = self.get_participants()
        test_groups = self._make_test_groups(participants)

        # Choose a fixed validation participant
        val_participant = participants[0]

        loso_splits = []
        for test_participants in test_groups:
            # Validation participant must not be in test group
            if val_participant in test_participants:
                # If validation participant is in test, pick next available
                val_candidates = [p for p in participants if p not in test_participants]
                val_p = val_candidates[0]
            else:
                val_p = val_participant

            train_p = [p for p in participants if p not in test_participants and p != val_p]

            loso_splits.append((train_p, [val_p], test_participants))

        return loso_splits




def get_dataset(args, train_subjects, val_subjects, test_subjects, use_cache=True, cache_dir='/mimer/NOBACKUP/groups/focs/cache'):    

    os.makedirs(cache_dir, exist_ok=True)
    
    # Create cache key based on parameters
    cache_key  = f"{args.dataset_name}_{args.body_position}_{sorted(train_subjects)}_{sorted(val_subjects)}_{sorted(test_subjects)}"
    cache_hash = hashlib.md5(cache_key.encode()).hexdigest()
    cache_file = os.path.join(cache_dir, f"{args.dataset_name}_datasets_{cache_hash}.pkl")

    # Try to load from cache
    if use_cache and os.path.exists(cache_file):
        print(f"Loading {args.dataset_name} datasets from cache: {cache_file}")
        try:
            with open(cache_file, 'rb') as f:
                cached_data = pickle.load(f)

            train_sequences = cached_data['train_sequences']
            val_sequences   = cached_data['val_sequences']
            test_sequences  = cached_data['test_sequences']

            train_window = cached_data['train_windows']
            val_window   = cached_data['val_windows']
            test_window  = cached_data['test_windows']

            # Dynamically create dataset object based on dataset_name
            if args.dataset_name == 'PAMAP2':
                dataset_object = PAMAP2(
                    train=train_subjects,
                    validation=val_subjects,
                    test=test_subjects,
                    current_directory=args.data_path
                )
            elif args.dataset_name == 'MHEALTH':
                dataset_object = MHEALTH(
                    train=train_subjects,
                    validation=val_subjects,
                    test=test_subjects,
                    current_directory=args.data_path
                )
            elif args.dataset_name == 'REALDISP':
                
                dataset_object = REALDISP(
                    train=train_subjects,
                    validation=val_subjects,
                    test=test_subjects,
                    current_directory=args.data_path
                )
            elif args.dataset_name == 'WEAR':
                from Experiment10.dataloaders.WEAR import WEAR
                dataset_object = WEAR(
                    train=train_subjects,
                    validation=val_subjects,
                    test=test_subjects,
                    current_directory=args.data_path
                )
            # Add more datasets here as needed
            else:
                raise ValueError(f"Dataset {args.dataset_name} not recognized.")

            # Initialize dataset object with cached data if needed
            dataset_object.training_cleaned   = train_sequences
            dataset_object.validation_cleaned = val_sequences
            dataset_object.test_cleaned       = test_sequences
            
            dataset_object.training_final     = train_window
            dataset_object.validation_final   = val_window
            dataset_object.testing_final      = test_window

            return dataset_object
        except Exception as e:
            print(f"Cache loading failed: {e}, regenerating data...")


    ds = GetDataset(
        dataset_name=args.dataset_name,
        data_path=args.data_path,
        training_participants=train_subjects,
        validation_participants=val_subjects,
        test_participants=test_subjects
    ).get_dataset()

    cache_data = {
                'train_sequences': ds.training_cleaned ,
                'val_sequences': ds.validation_cleaned,
                'test_sequences': ds.test_cleaned,
                'train_windows': ds.training_final,
                'val_windows': ds.validation_final,
                'test_windows': ds.testing_final,
                'config': {
                    'train_subjects': train_subjects,
                    'val_subjects': val_subjects,
                    'test_subjects': test_subjects
                }
            }
            
    try:
        with open(cache_file, 'wb') as f:
            pickle.dump(cache_data, f)
        print(f"✓ Cached data to: {cache_file}")
    except Exception as e:
        print(f"Warning: Could not cache data: {e}")

    return ds


def get_num_classes(dataset_name: str) -> int:
    if dataset_name == 'PAMAP2':
        return 12
    elif dataset_name == 'MHEALTH':
        return 12
    elif dataset_name == 'REALDISP':
        return 33
    elif dataset_name == 'WEAR':
        return 19
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
def cv_groups(dataset_name: str) -> int:
    if dataset_name == 'PAMAP2':
        return 2
    elif dataset_name == 'MHEALTH':
        return 2
    elif dataset_name == 'REALDISP':
        return 4
    elif dataset_name == 'WEAR':
        return 5
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")


from collections import defaultdict
import numpy as np

def sampling_function_per_class(dataset, samples_per_class: int, seed: int):
    """
    Samples `samples_per_class` items per class from `dataset` (list of Window-like objects),
    reproducibly controlled by `seed`.

    Assumes class label is `w.y`.

    Args:
        dataset: list of Window objects (e.g., output of original_dataset)
        samples_per_class: X samples per class
        seed: seed for reproducible sampling

    Returns:
        list of Window objects (subset of input objects)
    """
    if samples_per_class != 1000000:
        # group indices by class
        by_class = defaultdict(list)
        for i, w in enumerate(dataset):
            by_class[w.y].append(i)

        # seed RIGHT before sampling (local RNG => reproducible + doesn't affect global randomness)
        rng = np.random.default_rng(seed)

        chosen_indices = []
        # iterate classes in sorted order for determinism (important!)
        for cls in sorted(by_class.keys()):
            idxs = by_class[cls]
            n = len(idxs)

            if n < samples_per_class:
                chosen = idxs  # take all
            else:
                chosen = rng.choice(idxs, size=samples_per_class, replace=False).tolist()

            chosen_indices.extend(chosen)

        return [dataset[i] for i in chosen_indices]
    else:
        return dataset
