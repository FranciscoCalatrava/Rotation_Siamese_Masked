import pandas as pd
import numpy as np
from scipy.signal import butter, lfilter
import re
from collections import defaultdict
import os
import sys
import ast
from collections import Counter

ROOT_PATH = os.getenv('ROOT_PROJECT')

if ROOT_PATH is not None:
    sys.path.append(ROOT_PATH)
else:
    print("Environment variable not found.")


def get_position_labels():
    """Return mapping from sensor location strings to integer labels."""
    return {
        'RightArm': 0,
        'LeftArm': 1,
        'RightLeg': 2,
        'LeftLeg': 3
    }


class WEAR():
    def __init__(self, train, validation, test, current_directory=None):
        self.train_participant = train
        self.validation_participant = validation
        self.test_participant = test

        self.training = None
        self.test = None
        self.validation = None

        self.training_cleaned = None
        self.test_cleaned = None
        self.validation_cleaned = None

        self.training_normalized = None
        self.test_normalized = None
        self.validation_normalized = None

        self.training_normalized_segmented = None
        self.test_normalized_segmented = None
        self.validation_normalized_segmented = None

        self.training_final = None
        self.validation_final = None
        self.test_final = None

        self.name = "WEAR"

        

        self.training_sensor_participant, self.validation_sensor_participant, self.test_sensor_participant = None, None, None

        self.period = 1 / 100

        # Use provided directory, environment variable, or current directory
        self.PATH = current_directory or os.getenv('ROOT_PROJECT') or os.getcwd()
        
        if not self.PATH:
            raise ValueError("No data directory specified. Please provide current_directory parameter.")
        

        # Create headers based on selected sensors
        self.headers = [
            "sbj_id",
            *(f"right_arm_acc_{axis}" for axis in ["x", "y", "z"]),
            *(f"right_leg_acc_{axis}" for axis in ["x", "y", "z"]),
            *(f"left_leg_acc_{axis}" for axis in ["x", "y", "z"]),
            *(f"left_arm_acc_{axis}" for axis in ["x", "y", "z"]),
            "label",
        ]
        
        
        
        # Sensor position mapping
        self.sensor_position_map = {
            'right_arm': 0,
            'left_arm': 1, 
            'right_leg': 2,
            'left_leg': 3
        }

        self.mapping = {
            0:0,
            1:1,
            2:2,
            3:3,
            4:4,
            5:5,
            6:6,
            7:7,
            8:8,
            9:9,
            10:10,
            11:11,
            12:12,
            13:13,
            14:14,
            15:15,
            16:16,
            17:17,
            18:18
        }

        # 2.  Build a dtype mapping
        self.dtype_map = {}
        for col in self.headers:
            if col == "sbj_id":
                self.dtype_map[col] = np.int64
            elif col == "label":
                # If labels are already integers 0–3, you can keep int64.
                # If you want them as a pandas Categorical:
                # dtype_map[col] = "category"
                self.dtype_map[col] = np.int64
            elif "_acc_" in col:
                # All accelerometer axes → float32 (or float64 if you need more precision)
                self.dtype_map[col] = np.float64
            else:
                # Any other column (just in case) → object/string
                self.dtype_map[col] = object



    

    def _classes_to_interger(self):
        return {
            '':0,
            'null': 0,
            'jogging': 1,
            'jogging (rotating arms)': 2,
            'jogging (skipping)': 3,
            'jogging (sidesteps)': 4,
            'jogging (butt-kicks)': 5,
            'stretching (triceps)': 6,
            'stretching (lunging)': 7,
            'stretching (shoulders)': 8,
            'stretching (hamstrings)': 9,
            'stretching (lumbar rotation)': 10,
            'push-ups': 11,
            'push-ups (complex)': 12,
            'sit-ups': 13,
            'sit-ups (complex)': 14,
            'burpees': 15,
            'lunges': 16,
            'lunges (complex)': 17,
            'bench-dips': 18
        }

    def get_sensor_columns(self, sensor_name):
        """Get column names for a specific sensor."""
        if sensor_name in ['right_arm', 'left_arm', 'right_leg', 'left_leg']:
            return [f"{sensor_name}_acc_{axis}" for axis in ["x", "y", "z"]]
        else:
            raise ValueError(f"Unknown sensor: {sensor_name}")
    
    def get_available_sensors(self):
        """Get list of available sensors."""
        return ['right_arm', 'left_arm', 'right_leg', 'left_leg']
    
    def set_selected_sensors(self, sensors):
        """Update selected sensors and regenerate headers."""
        if isinstance(sensors, str):
            sensors = [sensors]
        
        # Validate sensors
        available = self.get_available_sensors()
        for sensor in sensors:
            if sensor not in available:
                raise ValueError(f"Unknown sensor: {sensor}. Available sensors: {available}")
        
        self.selected_sensors = sensors
        
        # Regenerate headers
        self.headers = ["sbj_id"]
        for sensor in self.selected_sensors:
            self.headers.extend([f"{sensor}_acc_{axis}" for axis in ["x", "y", "z"]])
        self.headers.append("label")
        
        # Update dtype mapping
        self.dtype_map = {}
        for col in self.headers:
            if col == "sbj_id":
                self.dtype_map[col] = np.int64
            elif col == "label":
                self.dtype_map[col] = np.int64
            elif "_acc_" in col:
                self.dtype_map[col] = np.float64
            else:
                self.dtype_map[col] = object

    def check_data_availability(self):
        """Check if WEAR dataset files are available."""
        PATH_TRAIN = os.path.join(self.PATH, "data/kaggle/input/2nd-wear-dataset-challenge/train")
        PATH_TEST = os.path.join(self.PATH, "data/kaggle/input/2nd-wear-dataset-challenge/test.csv")
        
        train_exists = os.path.exists(PATH_TRAIN)
        test_exists = os.path.exists(PATH_TEST)
        
        print("=== WEAR Data Availability Check ===")
        print(f"Data directory: {self.PATH}")
        print(f"Training data: {'✅ Found' if train_exists else '❌ Not found'} - {PATH_TRAIN}")
        print(f"Test data: {'✅ Found' if test_exists else '❌ Not found'} - {PATH_TEST}")
        
        if not train_exists or not test_exists:
            print("\n💡 To use WEAR dataset:")
            print("1. Download the WEAR dataset from Kaggle")
            print("2. Extract it to your data directory")  
            print("3. Ensure the structure is:")
            print("   your_data_dir/")
            print("   └── data/")
            print("       └── kaggle/")
            print("           └── input/")
            print("               └── 2nd-wear-dataset-challenge/")
            print("                   ├── train/")
            print("                   │   ├── sbj_0.csv")
            print("                   │   ├── sbj_1.csv")
            print("                   │   └── ...")
            print("                   └── test.csv")
            print("4. Provide the path to 'your_data_dir' when creating WEAR dataloader")
            
        return train_exists and test_exists

    def get_datasets(self):

        # Use the correct path structure for WEAR competition data
        if self.PATH is None:
            # Default to the known path structure
            base_path = "/home/focs/Documents/Experiments/WEARCompetition"
        else:
            base_path = self.PATH

        PATH_TRAIN = os.path.join(base_path, "datasets/WEAR/kaggle/input/2nd-wear-dataset-challenge/train")

        print(f"🔍 WEAR DEBUG: Looking for training data in: {PATH_TRAIN}")
        
        # Check if training path exists
        if not os.path.exists(PATH_TRAIN):
            raise FileNotFoundError(f"Training data directory not found: {PATH_TRAIN}")

        training = {a: 0 for a in self.train_participant}
        validation = {a: 0 for a in self.validation_participant}
        test = {a: 0 for a in self.test_participant}



        capture_id_re = re.compile(r"^sbj_([0-9]+)(?:_[0-9]+)?\.csv$")
        files_by_subject = defaultdict(list)
        for fname in os.listdir(PATH_TRAIN):
            m = capture_id_re.match(fname)
            if m:
                subj_id_str = m.group(1)   # e.g. "14", "0", "21", etc.
                print(os.path.join(PATH_TRAIN, fname))
                files_by_subject[subj_id_str].append(os.path.join(PATH_TRAIN, fname))

        print(files_by_subject)




        # print(training)

        # Load training participants
        for b in training.keys():
            for data_path in files_by_subject[str(b)]:
                data = pd.read_csv(data_path, sep=',', na_filter=False)
                data.columns = self.headers  # Use all headers first
                data['label'] = data['label'].map(self._classes_to_interger())
                # Filter to selected sensors
                data = data[self.headers]
                training[b] = data
        
        # Load validation participants
        for b in validation.keys():
            for data_path in files_by_subject[str(b)]:
                data = pd.read_csv(data_path, sep=',', na_filter=False)
                data.columns = self.headers  # Use all headers first
                data['label'] = data['label'].map(self._classes_to_interger())
                # Filter to selected sensors
                data = data[self.headers]
                validation[b] = data
        
        # Load test participants (from training directory, not competition test file)
        for b in test.keys():
            for data_path in files_by_subject[str(b)]:
                data = pd.read_csv(data_path, sep=',', na_filter=False)
                data.columns = self.headers  # Use all headers first
                data['label'] = data['label'].map(self._classes_to_interger())
                # Filter to selected sensors
                data = data[self.headers]
                test[b] = data

        self.training = training
        self.test = test  # Now using training data files for test participants
        self.validation = validation

    def normalize(self):
        training_normalized   = {a: 0 for a in self.training_cleaned.keys()}
        test_normalized       = {a: 0 for a in self.test_cleaned.keys()}
        validation_normalized = {a: 0 for a in self.validation_cleaned.keys()}

        max = pd.DataFrame(np.zeros((1, len(self.headers))), columns=self.headers)
        min = pd.DataFrame(np.zeros((1, len(self.headers))), columns=self.headers)

        min_aux, max_aux = None, None

        # print(self.validation_cleaned)

        for a in training_normalized.keys():
            max_aux = self.training_cleaned[a].max(axis='rows')
            min_aux = self.training_cleaned[a].min(axis='rows')
            for indx, a in enumerate(max):
                if max.iloc[0, indx] < max_aux.iloc[indx]:
                    max.iloc[0, indx] = max_aux.iloc[indx]
                if min.iloc[0, indx] > min_aux.iloc[indx]:
                    min.iloc[0, indx] = min_aux.iloc[indx]

        print("I have passed this")

        for a in training_normalized.keys():
            training_normalized[a] = pd.DataFrame(((self.training_cleaned[a].values - min.values) / (max.values - min.values)), columns=self.headers)
            training_normalized[a]["label"] = self.training_cleaned[a]["label"]

        for a in validation_normalized.keys():
            validation_normalized[a] = pd.DataFrame(((self.validation_cleaned[a].values - min.values) / (max.values - min.values)), columns=self.headers)
            validation_normalized[a]["label"] = self.validation_cleaned[a]["label"]

        for a in test_normalized.keys():
            test_normalized[a] = pd.DataFrame(((self.test_cleaned[a].values - min.values) / (max.values - min.values)), columns=self.headers)
            test_normalized[a]["label"] = self.test_cleaned[a]["label"]

        self.training_normalized = self.training_cleaned
        self.test_normalized = self.test_cleaned
        self.validation_normalized = self.validation_cleaned

        # print(validation_normalized)

    def segment_data(self, data_dict, window_size, overlap):
        """
        Segments the data into fixed-width windows with overlapping and assigns the 
        majority label to each segment (if multiple labels exist in the segment).

        :param data_dict: Dictionary with participant ID as keys and DataFrames as values.
                        Assumes that the label is in the second column (index 1).
        :param window_size: The size of each window (number of rows).
        :param overlap: The overlap between consecutive windows (number of rows).
        :return: A dictionary with the same keys as data_dict and values as lists of segmented DataFrames.
        """
        segmented_data = {}

        for participant_id, df in data_dict.items():
            num_rows = len(df)
            segments = []
            start = 0

            while start < num_rows:
                end = start + window_size
                if end > num_rows:
                    break

                segment = df.iloc[start:end, :].copy()  # Make a copy to avoid modifying the original

                # Calculate the majority label in this segment
                label_counts = Counter(segment.iloc[:, -1])
                majority_label = label_counts.most_common(1)[0][0]
                
                # Replace all labels in the segment with the majority label
                segment.iloc[:, -1] = majority_label

                segments.append(segment)
                start += overlap

            segmented_data[participant_id] = segments

        return segmented_data

    def clean_nan(self, data):
        data_clean = {a: 0 for a in data.keys()}
        for a in data.keys():
            data_aux = data[a].ffill(axis=0).bfill(axis=0)
            data_clean[a] = data_aux
        return data_clean

    def butter_lowpass(self, cutoff, fs, order):
        nyq = 0.5 * fs
        normal_cutoff = cutoff / nyq
        b, a = butter(order, normal_cutoff, btype='low', analog=False)
        return b, a

    def butter_lowpass_filter(self, data, cutoff, fs, order):
        b, a = self.butter_lowpass(cutoff, fs, order=order)
        y = lfilter(b, a, data)
        return y

    def check_timestamp(self, df):
        frequency_ms = (1 / 100)
        # print(df.head(10))

        expected_timestamps = pd.Series(np.arange(df.index.min(), df.index.max() + frequency_ms, frequency_ms))
        missing_timestamps = expected_timestamps[~expected_timestamps.isin(df.index)]
        return missing_timestamps
    
    def _clean_empty(self, data_frame):

        clean_dataframe = {}
        for key, value in data_frame.items():
            training_mask = (value == "")
            rows_with_empty = training_mask.any(axis=1)
            df = value.loc[~rows_with_empty].copy()

            # 2) reset index so that it goes 0,1,2,…,n-1
            df = df.reset_index(drop=True)

            # 3) cast to the correct dtypes
            df = df.astype(self.dtype_map)

            clean_dataframe[key] = df

        return clean_dataframe
    






    def preprocessing(self):
        training_cleaned_aux   = self.clean_nan(self.training)
        test_cleaned_aux       = self.clean_nan(self.test)
        validation_cleaned_aux = self.clean_nan(self.validation)

        lenght = 0
        for a in training_cleaned_aux.keys():
            training_cleaned_aux[a] = training_cleaned_aux[a][training_cleaned_aux[a]["label"] != 0]
            training_cleaned_aux[a].reset_index(drop=True, inplace=True)
            lenght = lenght + len(training_cleaned_aux[a])
        for a in validation_cleaned_aux.keys():
            validation_cleaned_aux[a] = validation_cleaned_aux[a][validation_cleaned_aux[a]["label"] != 0]
            validation_cleaned_aux[a].reset_index(drop=True, inplace=True)
            lenght = lenght + len(validation_cleaned_aux[a])
        for a in test_cleaned_aux.keys():
            test_cleaned_aux[a] = test_cleaned_aux[a][test_cleaned_aux[a]["label"] != 0]
            test_cleaned_aux[a].reset_index(drop=True, inplace=True)
            lenght = lenght + len(test_cleaned_aux[a])

        # print(f"The lenght is {lenght}")

        for a in training_cleaned_aux.keys():
            # print(training_cleaned_aux[a].iloc[::2].shape)
            training_cleaned_aux[a] = training_cleaned_aux[a]
            training_cleaned_aux[a].reset_index(drop=True, inplace=True)
        for a in validation_cleaned_aux.keys():
            validation_cleaned_aux[a] = validation_cleaned_aux[a]
            validation_cleaned_aux[a].reset_index(drop=True, inplace=True)
        for a in test_cleaned_aux.keys():
            test_cleaned_aux[a] = test_cleaned_aux[a]
            test_cleaned_aux[a].reset_index(drop=True, inplace=True)


        self.training_cleaned    = self._clean_empty(training_cleaned_aux).copy()
        self.test_cleaned        = self._clean_empty(test_cleaned_aux).copy()
        self.validation_cleaned = self._clean_empty(validation_cleaned_aux).copy()

    def data_segmentation(self):
        train_data_segmented = self.segment_data(self.training_normalized, 128, 64)
        validation_data_segmented = self.segment_data(self.validation_normalized, 128, 64)
        test_data_segmented = self.segment_data(self.test_normalized, 128, 64)

        self.training_normalized_segmented = train_data_segmented
        self.test_normalized_segmented = test_data_segmented
        self.validation_normalized_segmented = validation_data_segmented

    def prepare_dataset(self):

        training, validation, testing = [], [], []

        for a in self.training_normalized_segmented.keys():
            for b in self.training_normalized_segmented[a]:
                training.append((np.transpose(b.to_numpy()), self.mapping[int(b.iloc[0, -1])],  int(a)))
        for a in self.validation_normalized_segmented.keys():
            for b in self.validation_normalized_segmented[a]:
                validation.append((np.transpose(b.to_numpy()),self.mapping[int(b.iloc[0, -1])], int(a)))
        for a in self.test_normalized_segmented.keys():
            for b in self.test_normalized_segmented[a]:
                testing.append((np.transpose(b.to_numpy()),self.mapping[int(b.iloc[0, -1])], int(a)))

        self.training_final = training
        self.validation_final = validation
        self.testing_final = testing


    def get_sensor_indices(self, sensor_name):
        sensor_map = {
            "right_wrist": [1,2,3],   #* hand sensors +- 16 g acceleration + gyro
            "left_wrist":  [10,11,12], # chest sensors start at index 22 and end at 41 (exclusive)
            "right_ankle": [4,5,6],  # ankle sensors start at index 42 and end at 61 (exclusive)
            "left_ankle" : [7,8,9]
        }
        if sensor_name not in sensor_map:
            raise ValueError(f"Unknown sensor name: {sensor_name}")
         
        return sensor_map[sensor_name]
    
    def get_label_index(self):
        return -1  # activityID is at index 1





    def get_dataset_info(self):
        """Get information about the current dataset configuration."""
        info = {
            'selected_sensors': self.selected_sensors,
            'num_sensors': len(self.selected_sensors),
            'sensor_channels': len(self.selected_sensors) * 3,  # 3 axes per sensor
            'train_participants': self.train_participant,
            'validation_participants': self.validation_participant,
            'test_participants': self.test_participant,
            'headers': self.headers
        }
        return info
    
    def print_dataset_info(self):
        """Print dataset configuration information."""
        info = self.get_dataset_info()
        print("=== WEAR Dataset Configuration ===")
        print(f"Selected sensors: {info['selected_sensors']}")
        print(f"Number of sensors: {info['num_sensors']}")
        print(f"Total sensor channels: {info['sensor_channels']}")
        print(f"Train participants: {info['train_participants']}")
        print(f"Validation participants: {info['validation_participants']}")
        print(f"Test participants: {info['test_participants']}")
        print(f"Data headers: {info['headers']}")
        print("==================================")

    def get_sensor_data_only(self, data_dict, sensor_name):
        """Extract data for a specific sensor from the dataset."""
        if sensor_name not in self.get_available_sensors():
            raise ValueError(f"Unknown sensor: {sensor_name}")
        
        sensor_cols = self.get_sensor_columns(sensor_name)
        filtered_data = {}
        
        for participant, df in data_dict.items():
            if all(col in df.columns for col in sensor_cols):
                filtered_df = df[['sbj_id'] + sensor_cols + ['label']].copy()
                filtered_data[participant] = filtered_df
        
        return filtered_data


def create_wear_dataloader(train_participants, validation_participants, test_participants, 
                          current_directory=None, selected_sensors=None):
    """
    Create and initialize a WEAR dataloader with specified sensor selection.
    
    Args:
        train_participants: List of participant IDs for training
        validation_participants: List of participant IDs for validation  
        test_participants: List of participant IDs for testing
        current_directory: Path to the data directory (optional)
        selected_sensors: List of sensors to include. Options: 
                         ['right_arm', 'left_arm', 'right_leg', 'left_leg']
                         Or single sensor string like 'right_arm'
                         If None, includes all sensors
    
    Returns:
        Initialized WEAR dataloader ready for use
        
    Example:
        # Load only right arm data
        loader = create_wear_dataloader([1,2,3], [4], [5], 
                                       selected_sensors='right_arm')
        
        # Load both arm sensors
        loader = create_wear_dataloader([1,2,3], [4], [5], 
                                       selected_sensors=['right_arm', 'left_arm'])
        
        # Load all sensors (default)
        loader = create_wear_dataloader([1,2,3], [4], [5])
    """
    
    # Create the dataloader
    wear_loader = WEAR(train_participants, validation_participants, test_participants,
                       current_directory=current_directory, selected_sensors=selected_sensors)
    
    # Print configuration info
    wear_loader.print_dataset_info()
    
    return wear_loader


def load_wear_dataset_complete(train_participants, validation_participants, test_participants,
                              current_directory=None, selected_sensors=None):
    """
    Complete pipeline to load and preprocess WEAR dataset with sensor selection.
    
    Args:
        train_participants: List of participant IDs for training
        validation_participants: List of participant IDs for validation  
        test_participants: List of participant IDs for testing
        current_directory: Path to the data directory (optional)
        selected_sensors: List of sensors to include or single sensor string
    
    Returns:
        Tuple of (training_final, validation_final, testing_final) datasets
        
    Example:
        # Load right hand (arm) only
        train, val, test = load_wear_dataset_complete([1,2,3], [4], [5], 
                                                     selected_sensors='right_arm')
        
        # Load left hand (arm) only  
        train, val, test = load_wear_dataset_complete([1,2,3], [4], [5],
                                                     selected_sensors='left_arm')
    """
    
    print("Loading WEAR dataset...")
    
    # Create dataloader
    wear_loader = create_wear_dataloader(train_participants, validation_participants, 
                                        test_participants, current_directory, selected_sensors)
    
    # Execute full pipeline
    print("1. Loading raw datasets...")
    wear_loader.get_datasets()
    
    print("2. Preprocessing data...")
    wear_loader.preprocessing()
    
    print("3. Normalizing data...")  
    wear_loader.normalize()
    
    print("4. Segmenting data...")
    wear_loader.data_segmentation()
    
    print("5. Preparing final datasets...")
    wear_loader.prepare_dataset()
    
    print("Dataset loading complete!")
    
    return wear_loader.training_final, wear_loader.validation_final, wear_loader.testing_final


def create_wear_subject_folds(participants=None, num_folds=5, fixed_val_participant=21, shuffle=False, random_seed=42):
    """
    Create subject-wise cross-validation folds for WEAR dataset.
    
    With 22 participants (0-21), creates sequential test folds:
    - Fold 0: test participants [0,1,2,3,4]
    - Fold 1: test participants [5,6,7,8,9] 
    - Fold 2: test participants [10,11,12,13,14]
    - Fold 3: test participants [15,16,17,18,19]
    - Fold 4: test participants [20,21]
    - Same validation participant across all folds (default: participant 21)
    
    Args:
        participants: List of participant IDs (default: [0, 1, ..., 21] for 22 participants)
        num_folds: Number of folds to create (default: 5)
        fixed_val_participant: Participant to use for validation across all folds (default: 21)
        shuffle: Whether to shuffle participants before creating folds (default: False for sequential)
        random_seed: Random seed for reproducibility (only used if shuffle=True)
        
    Returns:
        List of tuples: [(train_participants, val_participant, test_participants), ...]
        
    Example:
        folds = create_wear_subject_folds()
        for i, (train, val, test) in enumerate(folds):
            print(f"Fold {i}: Train={train}, Val={val}, Test={test}")
    """
    
    if participants is None:
        participants = list(range(22))  # 0 to 21 for 22 participants
    
    if shuffle:
        import random
        random.seed(random_seed)
        participants = participants.copy()
        random.shuffle(participants)
    
    total_participants = len(participants)
    if total_participants != 22:
        print(f"Warning: Expected 22 participants, got {total_participants}")
    
    # For 22 participants and 5 folds: 4 folds of 5 participants + 1 fold of 2 participants
    # Sequential assignment: [0-4], [5-9], [10-14], [15-19], [20-21]
    if total_participants == 22 and num_folds == 5:
        fold_test_sizes = [5, 5, 5, 5, 2]  # 4 folds of 5, 1 fold of 2
    else:
        # General case: distribute as evenly as possible
        base_test_size = total_participants // num_folds
        remainder = total_participants % num_folds
        
        fold_test_sizes = [base_test_size] * num_folds
        # Distribute remainder participants to first few folds
        for i in range(remainder):
            fold_test_sizes[i] += 1
    
    print(f"Creating {num_folds} folds with test sizes: {fold_test_sizes}")
    print(f"Using participant {fixed_val_participant} for validation across all folds")
    
    folds = []
    start_idx = 0
    
    for fold_idx in range(num_folds):
        test_size = fold_test_sizes[fold_idx]
        
        # Get test participants for this fold (sequential)
        test_participants = participants[start_idx:start_idx + test_size]
        
        # Remaining participants for train/validation
        remaining_participants = participants[:start_idx] + participants[start_idx + test_size:]
        
        # Use fixed validation participant if available, otherwise use first remaining
        if fixed_val_participant is not None and fixed_val_participant in remaining_participants:
            val_participant = [fixed_val_participant]
            train_participants = [p for p in remaining_participants if p != fixed_val_participant]
        else:
            # Fallback: use first remaining participant as validation
            val_participant = [remaining_participants[0]]
            train_participants = remaining_participants[1:]
        
        folds.append((train_participants, val_participant, test_participants))
        start_idx += test_size
    
    return folds


def print_fold_info(folds):
    """Print detailed information about the created folds."""
    
    print("\n=== WEAR Dataset Subject-wise Folds ===")
    print(f"Total folds: {len(folds)}")
    
    all_test_participants = set()
    
    for i, (train, val, test) in enumerate(folds):
        print(f"\nFold {i}:")
        print(f"  Train participants ({len(train)}): {sorted(train)}")
        print(f"  Validation participant (1): {val}")
        print(f"  Test participants ({len(test)}): {sorted(test)}")
        
        # Check for overlaps
        test_set = set(test)
        if test_set & all_test_participants:
            print(f"  ⚠️  WARNING: Overlap detected with previous folds!")
        all_test_participants.update(test_set)
    
    print(f"\nTotal unique test participants across all folds: {len(all_test_participants)}")
    print(f"Test participants: {sorted(all_test_participants)}")
    
    # Verify no overlaps
    if len(all_test_participants) == sum(len(test) for _, _, test in folds):
        print("✅ No overlaps between folds - Good!")
    else:
        print("❌ Overlaps detected between folds!")


def run_wear_cross_validation_experiment(selected_sensors=None, current_directory=None, 
                                        num_folds=5, random_seed=42):
    """
    Run complete cross-validation experiment on WEAR dataset.
    
    Args:
        selected_sensors: Sensors to use (e.g., 'right_arm', ['right_arm', 'left_arm'])
        current_directory: Path to data directory
        num_folds: Number of CV folds
        random_seed: Random seed for fold creation
        
    Returns:
        List of (fold_id, train_data, val_data, test_data) tuples
    """
    
    print("=== WEAR Cross-Validation Experiment ===")
    
    # Create folds
    folds = create_wear_subject_folds(num_folds=num_folds, random_seed=random_seed)
    print_fold_info(folds)
    
    experiment_results = []
    
    for fold_idx, (train_participants, val_participants, test_participants) in enumerate(folds):
        
        print(f"\n--- Processing Fold {fold_idx} ---")
        
        try:
            # Load data for this fold
            train_data, val_data, test_data = load_wear_dataset_complete(
                train_participants, 
                val_participants, 
                test_participants,
                current_directory=current_directory,
                selected_sensors=selected_sensors
            )
            
            experiment_results.append((fold_idx, train_data, val_data, test_data))
            
            print(f"Fold {fold_idx} completed successfully:")
            print(f"  Training samples: {len(train_data)}")
            print(f"  Validation samples: {len(val_data)}")
            print(f"  Test samples: {len(test_data)}")
            
        except Exception as e:
            print(f"Error processing fold {fold_idx}: {e}")
            experiment_results.append((fold_idx, None, None, None))
    
    return experiment_results