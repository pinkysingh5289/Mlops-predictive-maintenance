from src.logger import logger
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer,KNNImputer
from sklearn.preprocessing import MinMaxScaler,OneHotEncoder
from imblearn.over_sampling import SMOTE
def data_preprocessing(df):
    try:
        '''
        step1: drop the duplicated value
        step2: feature engineering is optional
        step3: split the data in x and y
        step4: split the data in train and test
        step5: segregate categorical and numerical columns
        step6: build numerical pipeline
        step7: build categorical pipeline
        step8: use column transformer to concat numerical and categorical pipeline
        step9: fit the transformer on train and test
        step10: use target column balance technique SMOTE(over sampling technique)
        step11: return train and test values
        '''
        logger.info('Data Preprocessing Started...')
        #stp1
        df.drop_duplicates(inplace = True)
        logger.info(f'after dropping {df.shape}')
        #stp2
        #stp3
        x = df.drop(columns = ['record_id', 'timestamp',
                               'mine_id', 'conveyor_id', 
                               'idler_id','failure_within_7_days'])
        y = df['failure_within_7_days']

        logger.info(f'indpendent column : {x.columns} and target columns : {y.name}')
        #stp4
        xtrain,xtest,ytrain,ytest = train_test_split(x,y,
                                                     test_size=0.3,
                                                     random_state=1)
        logger.info(f'Train and Test Data : {xtrain.shape},{xtest.shape}')
        #stp5
        numerical_col =xtrain.select_dtypes(exclude = 'object').columns
        categorical_col = xtrain.select_dtypes(include = 'object').columns
        #stp6
        numerical_pipeline = Pipeline([('impute',KNNImputer()),
                                       ('Scaling',MinMaxScaler())])
        #stp7
        categorical_Pipeline = Pipeline([('impute',SimpleImputer(strategy = 'most_frequent')),
                                         ('encode',OneHotEncoder(handle_unknown = 'ignore'))])
        #step8
        transformer = ColumnTransformer([('numerical_pipeline',numerical_pipeline,numerical_col),
                                     ('categorical_pipeline',categorical_Pipeline,categorical_col)])
        #stp9
        xtrain_transform = transformer.fit_transform(xtrain)
        xtest_transform = transformer.transform(xtest)
        #stp10
        sm = SMOTE(random_state = 1)
        xtrain_resample,ytrain_resample = sm.fit_resample(xtrain_transform,ytrain)
        #stp11

        logger.info('Data PreProcessing completed successfully...')
        return xtrain_resample,xtest_transform,ytrain_resample,ytest
    except Exception as e :
        logger.exception(f'The Exception occurs {e}...')
    raise 