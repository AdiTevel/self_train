from segment_anything import sam_model_registry
from segment_anything import SamPredictor
from onnx_utils import ONNXModelSession
import torch
import cv2
import numpy as np
sam_chkpoints = '/home/tevel/workspace/models/SAM/sam_vit_b_01ec64.pth'
onnx_path = '/home/tevel/workspace/models/Tevel_onnx/segmentation/deeplabv3_resnet50_tevel_multiclass_full_frame/deeplabv3_resnet50_tevel_multiclass_full_frame.onnx'
segment_tevel = ONNXModelSession(onnx_path)
image_path = '/home/tevel/workspace/tf_projects/notebooks/data/ann_posutre/train_folder/pose3/annframes/vid_231113_130905_C.avi7440.jpg'
image = cv2.imread(image_path)
if image is None:
    raise ValueError(f"Image not found at {image_path}")
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) # Convert to RGB if needed
# image = cv2.resize(image, (320, 240), interpolation=cv2.INTER_AREA)  # Resize to match model input size
def create_colored_image_from_classes(class_matrix):
    """
    Create an image with different colors for each class number.

    Parameters:
        class_matrix (numpy.ndarray): A 2D matrix with integers representing class numbers.

    Returns:
        numpy.ndarray: A 3D image (H, W, 3) with colors corresponding to class numbers.
    """
    # Define a color map for classes (0-5)
    color_map = {
        0: (0, 0, 0),       # Black
        1: (255, 0, 0),     # Red
        2: (0, 255, 0),     # Green
        3: (0, 0, 255),     # Blue
        4: (255, 255, 0),   # Yellow
        5: (255, 0, 255)    # Magenta
    }

    # Create an empty image with 3 channels
    height, width = class_matrix.shape
    colored_image = np.zeros((height, width, 3), dtype=np.uint8)

    # Map each class to its corresponding color
    for cls, color in color_map.items():
        colored_image[class_matrix == cls] = color

    return colored_image
def create_colored_image_from_boolean(boolean_matrix, true_color=(0, 255, 255)):
    """
    Create a colored image for `True` values in a boolean matrix.

    Parameters:
        boolean_matrix (numpy.ndarray): A 2D boolean matrix.
        true_color (tuple): RGB color for `True` values (default is cyan).

    Returns:
        numpy.ndarray: A 3D image (H, W, 3) with the specified color for `True` values.
    """
    # Create an empty image with 3 channels
    height, width = boolean_matrix.shape
    colored_image = np.zeros((height, width, 3), dtype=np.uint8)

    # Assign the color to `True` values
    colored_image[boolean_matrix] = true_color

    return colored_image

def prepare_points_from_segmentation(segmentation_mask, num_points_per_class=1):
    """
    Prepare point coordinates and labels from a segmentation mask.

    Parameters:
        segmentation_mask (numpy.ndarray): A 2D array where each pixel is designated by an integer class.
        num_points_per_class (int): Number of points to sample per class.

    Returns:
        tuple: (point_coords, point_labels)
            - point_coords: Array of shape (N, 2) with (x, y) coordinates of sampled points.
            - point_labels: Array of shape (N,) with class labels for each point.
    """
    unique_classes = np.unique(segmentation_mask)
    point_coords = []
    point_labels = []

    for cls in [3]:
        # Get indices of pixels belonging to the current class
        class_indices = np.argwhere(segmentation_mask == cls)

        # Sample points from the class
        sampled_indices = class_indices[
            np.random.choice(class_indices.shape[0], min(num_points_per_class, class_indices.shape[0]), replace=False)
        ]
        sampled_indices = sampled_indices[:, ::-1]  # Convert (row, col) to (x, y)
        # Append sampled points and their labels
        point_coords.extend(sampled_indices)
        point_labels.extend([cls] * len(sampled_indices))

    return np.array(point_coords), np.array(point_labels)
img_mean = np.array([0.5, 0.5, 0.5])
img_std = np.array([0.5, 0.5, 0.5])

image_float = image/ 255.0
image_float = (image_float - img_mean)/img_std
image_float = image_float.astype(np.float32)
image_float = np.transpose([image_float], axes=[0, 3, 1, 2]).astype(np.float32)
# image_float = np.expand_dims(image_float, axis=0)  # Add batch dimension
seg = segment_tevel.run_inference(image_float)
seg = seg[0]
seg = np.argmax(seg, axis=0)  # Get the class with the highest score
model_type = 'vit_b'  # 'vit_b', 'vit_l', 'vit_h'
sam = sam_model_registry[model_type](checkpoint=sam_chkpoints)
device  = 'cuda' if torch.cuda.is_available() else 'cpu'
sam.to(device=device)
sam_predictor = SamPredictor(sam)
point_coords, point_labels = prepare_points_from_segmentation(seg)
print("Point Coordinates:", point_coords)
print("Point Labels:", point_labels)
sam_predictor.set_image(image)

masks, scores, logits = sam_predictor.predict(
    point_coords=point_coords,
    point_labels=point_labels,
    multimask_output=True  # Set to False if you want a single mask
)
painted_seg = create_colored_image_from_classes(seg)
painted_seg = cv2.addWeighted(image, 0.5, painted_seg, 1, -1)
painted_masks = []
for i in range(masks.shape[0]):
    painted_mask = create_colored_image_from_boolean(masks[i])
    painted_masks.append(painted_mask)
    painted_mask = cv2.addWeighted(image, 0.5, painted_mask, 1, -1)
    cv2.imshow(f'Mask {i+1}', painted_mask)
cv2.imshow('Segmentation', painted_seg)
cv2.waitKey(0)
print("Masks shape:", masks.shape)
print("scores:", scores)