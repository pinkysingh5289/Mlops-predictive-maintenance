from src.data_ingestion import data_ingestion
from src.logger import logger
from src.data_preprocessing import data_preprocessing
from src.model_builder import model_build
import pickle
from src.model_predictor import model_predict
from src.model_evaluator import model_evaluator

def main():
    try:
        #Step1 : Data Ingestion 
        df = data_ingestion()
        #stp2
        logger.info("preprocessing started....")
        xtrain_resample,xtest_transform,ytrain_resample,ytest = data_preprocessing(df)

        logger.info("model building started....")
        automl = model_build(xtrain_resample,ytrain_resample)

        logger.info("model building completed....")

        logger.info("model prediction started....")
        y_pred = model_predict(xtest_transform)
        logger.info("model prediction completed....")

        accuracy,precision,recall,f1,report = model_evaluator(ytest,y_pred)

    except Exception as e:
        logger.exception(f'an error occured during main execution:{e}')
        raise e
    
main()