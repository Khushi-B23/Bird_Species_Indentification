import pandas as pd
import os

# --- Configuration ---
# Set the path to the root directory of the CUB_200_2011 dataset
DATASET_PATH = './CUB_200_2011/CUB_200_2011/'

# --- 1. Load Core Image Information ---
print("Step 1: Loading core image information...")

# Use the reliable `delim_whitespace=True` for the files that are known to be clean.
img_paths = pd.read_csv(os.path.join(DATASET_PATH, 'images.txt'), delim_whitespace=True, names=['image_id', 'filepath'])
img_labels = pd.read_csv(os.path.join(DATASET_PATH, 'image_class_labels.txt'), delim_whitespace=True, names=['image_id', 'class_id'])
split = pd.read_csv(os.path.join(DATASET_PATH, 'train_test_split.txt'), delim_whitespace=True, names=['image_id', 'is_training'])
bboxes = pd.read_csv(os.path.join(DATASET_PATH, 'bounding_boxes.txt'), delim_whitespace=True, names=['image_id', 'x', 'y', 'width', 'height'])
class_names = pd.read_csv(os.path.join(DATASET_PATH, 'classes.txt'), delim_whitespace=True, names=['class_id', 'class_name'])

# --- 2. Merge Core Information into a Base DataFrame ---
print("Step 2: Merging core information...")

df = img_paths.merge(img_labels, on='image_id')
df = df.merge(split, on='image_id')
df = df.merge(bboxes, on='image_id')
df = df.merge(class_names, on='class_id')

# --- 3. Process and Reshape Part Locations ---
print("Step 3: Processing part locations...")

part_locs = pd.read_csv(os.path.join(DATASET_PATH, 'parts/part_locs.txt'), delim_whitespace=True, names=['image_id', 'part_id', 'x', 'y', 'visible'])
part_locs_wide = part_locs.pivot(index='image_id', columns='part_id', values=['x', 'y', 'visible'])
part_locs_wide.columns = [f'part_{col[1]}_{col[0]}' for col in part_locs_wide.columns]
part_locs_wide.reset_index(inplace=True)

df = df.merge(part_locs_wide, on='image_id')

# --- 4. ROBUST PARSING FOR THE PROBLEMATIC ATTRIBUTE FILE ---
print("Step 4: Manually parsing and aggregating attribute labels...")

attribute_data = []
attribute_file_path = os.path.join(DATASET_PATH, 'attributes/image_attribute_labels.txt')
column_names = ['image_id', 'attribute_id', 'is_present', 'certainty_id', 'time']

with open(attribute_file_path, 'r') as f:
    for i, line in enumerate(f):
        parts = line.strip().split()
        if len(parts) == 5: # Only process lines with exactly 5 fields
            attribute_data.append(parts)
        else:
            # Inform the user about the bad line but continue processing
            print(f"Warning: Skipping malformed line #{i+1} with {len(parts)} fields: {line.strip()}")

# Create DataFrame from the cleaned list of data
attr_labels = pd.DataFrame(attribute_data, columns=column_names)

# IMPORTANT: Convert columns to the correct numeric types after manual parsing
for col in attr_labels.columns:
    attr_labels[col] = pd.to_numeric(attr_labels[col], errors='coerce')


# --- Continue with processing the now-clean attribute data ---
attr_labels_wide = attr_labels.pivot_table(index='image_id', columns='attribute_id', values='is_present', aggfunc='mean')
attr_labels_wide = attr_labels_wide.add_prefix('attr_')
attr_labels_wide.reset_index(inplace=True)

df = df.merge(attr_labels_wide, on='image_id', how='left')

# --- 5. Save the Final CSV ---
print("Step 5: Saving the final CSV file...")

output_filename = 'cub_200_2011_all_features.csv'
df.to_csv(output_filename, index=False)

print(f"\nSuccessfully created '{output_filename}'!")
print(f"The final table has {df.shape[0]} rows and {df.shape[1]} columns.")