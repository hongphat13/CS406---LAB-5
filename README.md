# Mask Detection Prototype

This project is a prototype application for detecting whether people are wearing masks using a YOLO-based model. The application is built using Python and Streamlit, and it leverages the Ultralytics YOLO library for object detection.

## Requirements

### System Requirements

- **Operating System**: Windows, macOS, or Linux
- **Python Version**: Python 3.12 or higher
- **Hardware**: A machine with at least 4GB of RAM. A GPU is recommended for faster inference.

### Python Dependencies

The following Python libraries are required to run the project:

- `opencv-python`
- `pillow`
- `streamlit`
- `ultralytics`

You can install these dependencies using the `requirements.txt` file provided.

## Installation and Setup

1. **Clone the Repository**

   ```bash
   git clone <repository-url>
   cd <repository-folder>
   ```

2. **Set Up a Virtual Environment**
   Create and activate a virtual environment to isolate the project dependencies:

   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install Dependencies**
   Install the required Python libraries:

   ```bash
   pip install -r requirements.txt
   ```

4. **Download Model Artifacts**
   Ensure the following files are present in the `artifacts/` directory:

   - `yolo11s_mask_best.pt`: Pre-trained YOLO model weights
   - `label_map.json`: Label map for class IDs

   If these files are not available, contact the project owner or download them from the provided source.

## Running the Application

1. **Start the Streamlit App**
   Run the following command to start the application:

   ```bash
   streamlit run app.py
   ```

2. **Open the Application in Your Browser**
   After running the command, Streamlit will provide a local URL (e.g., `http://localhost:8501`). Open this URL in your browser to interact with the app.

3. **Upload Images**
   - Use the file uploader in the app to upload one or more images.
   - The app will display the original image, the processed image with bounding boxes, and statistics about mask usage.

## Project Structure

```
Lab_5/
├── app.py                 # Main application file
├── artifacts/             # Directory for model artifacts
│   ├── data.yaml          # Dataset configuration (if applicable)
│   ├── label_map.json     # Label map for class IDs
│   └── yolo11s_mask_best.pt # YOLO model weights
├── MaskFaceDataset/       # Dataset directory
│   ├── annotations/       # XML annotations for images
│   └── images/            # Image files
├── cs406-lab5-eda.ipynb   # Exploratory Data Analysis notebook
├── cs406-lab5-model.ipynb # Model training notebook
└── requirements.txt       # Python dependencies
```

## Notes

- This is a prototype application and may not work perfectly in all scenarios.
- The YOLO model used in this project is trained on a specific dataset and may require retraining for other datasets.

## License

This project is licensed under the MIT License. See the LICENSE file for details.

## Acknowledgments

- The YOLO library by Ultralytics
- Streamlit for the web application framework
- OpenCV and Pillow for image processing
