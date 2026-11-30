from src.data_ingestion import data_ingestion
from src.logger import logger
from src.data_preprocessing import data_preprocessing

def main():
    #Step1 : Data Ingestion 
    df = data_ingestion()
    #stp2
    xtrain_resample,xtest_transform,ytrain_resample,ytest = data_preprocessing(df)
    
    
main()