from src.logger import logger
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score,precision_score, recall_score, f1_score
from pathlib import Path

path_lib = Path(__file__).parent.parent # define base path

path_logs = path_lib/"logs"
path_models = path_lib/"models"

# def model_evaluator(ytest,y_pred):
#     logger.info('model evaluation started....')

#     report = classification_report(ytest,y_pred)
#     conf_matrix = confusion_matrix(ytest,y_pred)

#     logger.info(f'Classification Report : \n{report}')
#     logger.info(f'Confusion Matrix : \n{conf_matrix}')

#     logger.info('Model evaluation completed....')

#     return report ,conf_matrix


def model_evaluator(ytest,y_pred):
    try:
        accuracy = accuracy_score(ytest,y_pred)
        precision = precision_score(ytest,y_pred)
        recall = recall_score(ytest,y_pred)
        f1 = f1_score(ytest,y_pred)
        report = classification_report(ytest,y_pred)

        logger.info(f'Accuracy : {accuracy}\nPreciion : {precision}\nRecall:{recall}\nF1 score : {f1}\nclassification report : {report}')
        return {accuracy,precision,recall,f1,report}
    except Exception as e:
        logger.exception(f'an error occured during model evaluation:{e}')
        raise e
