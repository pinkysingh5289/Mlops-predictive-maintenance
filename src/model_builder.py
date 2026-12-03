from src.logger import logger
from flaml import AutoML
from pathlib import Path
import pickle
import joblib

#define the base path for projects
path_lib = Path(__file__).parent.parent

#define path for logs and models
path_logs = path_lib/"logs"
path_models = path_lib/"models"

#ensure directories exist
path_logs.mkdir(parents=True,exist_ok=True)
path_models.mkdir(parents=True,exist_ok=True)

def model_build(xtrain_resample,ytrain_resample):
    try:
        automl = AutoML()
        automl_settings ={
        "time_budget": 60,  # in seconds
        "metric": 'accuracy',
        "task": 'classification',
        "log_file_name": path_logs/"flaml.log",
        }

        automl.fit(xtrain_resample,
               ytrain_resample, 
               **automl_settings)
        
        #save the best model
        path_model = path_models/'best_model.pkl'

        #save the model using pickle
        with open(path_model,'wb') as f: #wb-write binary mode  - serialize means convert the object into a byte stream ,here we r soing serialization
            pickle.dump(automl,f)

        return automl

        
    except Exception as e:
        logger.exception(f'an error occured during model building:{e}')
        raise e

