from src.logger import logger
import pickle
import joblib
from pathlib import Path

path_lib = Path(__file__).parent.parent # define base path

path_logs = path_lib/"logs"
path_models = path_lib/"models" #define path for log and models

path_logs.mkdir(parents=True,exist_ok = True)
path_models.mkdir(parents=True,exist_ok=True)    


def model_predict(xtest_transform):
    try:
        #load the best model
        path_model = path_models/'best_model.pkl'

        with open(path_model,'rb') as f: #rb-read binary mode  - deserialize means convert the byte stream back to object ,here we r soing deserialization
            automl = pickle.load(f)

        y_pred = automl.predict(xtest_transform)

        return y_pred
    except Exception as e:
        logger.exception(f'an error occured during model prediction:{e}')
        raise e