from src.logger import logger 

def model_prediction(automl,X_test_transform):
    try: 
        logger.info('starting model prediction...')
        y_pred = automl.predict(X_test_transform)
        
        logger.info(f'Model prediction completed successfully.')
        
        return y_pred
    except Exception as e:
        logger.exception(f'Error occured in model_prediction: (e)')
    raise     