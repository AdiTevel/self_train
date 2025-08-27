import torch
import onnx
from onnx import checker
import onnxruntime as ort
import numpy as np



class ONNXModelSession:
    def __init__(self, onnx_path):
        """
        Initializes the ONNX model session.

        Parameters:
            onnx_path (str): Path to the ONNX model file.
        """
        # Load the ONNX model
        self.session = ort.InferenceSession(onnx_path)

        # Get input and output names
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def run_inference(self, input_tensor):
        """
        Runs inference on the ONNX model.

        Parameters:
            input_tensor (torch.Tensor): Input tensor for the model.

        Returns:
            np.ndarray: The output of the ONNX model.
        """
        # Convert input tensor to NumPy array
        if isinstance(input_tensor, torch.Tensor):
            input_tensor = input_tensor.cpu()
        # input_data = input_tensor.numpy().astype(np.float32)

        # Run inference
        outputs = self.session.run([self.output_name], {self.input_name: input_tensor})

        return outputs[0]
    def extract_angles_from_results(self, results):
        """
        Extracts angles from the ONNX model results.

        Parameters:
            results (np.ndarray): The output of the ONNX model.

        Returns:
            np.ndarray: The extracted angles.
        """
        # Assuming the output is a 2D array with angles in the second column
        if results.ndim == 2 and results.shape[1] > 1:
            return results[:, 1]
        else:
            raise ValueError("Invalid results format for angle extraction.")
# Example usage
