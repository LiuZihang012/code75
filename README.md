Step 1: Download the dataset from the following link:

https://www.kaggle.com/datasets/mnassrib/ms-coco

https://www.kaggle.com/datasets/steubk/wikiart?select=Baroque

https://www.kaggle.com/datasets/benjaminkz/places365

https://www.kaggle.com/datasets/alexanderliao/artbench10/data

Step 2: Open the Python application.

Step 3: Navigate to the project folder named final_code.

Step 4: Enter the path to your dataset, Example

        CONTENT_DIR = r"path to the content dataset folder  path"
               
        STYLE_DIR = r"path to the style dataset folder  path"  

Step 5: Run the code.py file.

Step 6: After the training process is complete, the terminal will display the evaluation metrics, including PIQE,

        NIQE, UQI, FSIM, PSNR, SSIM, FID, MSE, RMSE, and MOS. 

        The evaluation metrics will also be saved in a JSON file named metrics_output.json in the project's  output folder.
