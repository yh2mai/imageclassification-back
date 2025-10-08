# imageclassification-back
Backend repository for imageclassification
API design:

GET /v1/predict
Download the image using the url to local folder and rescale it to 32*32 size. Use the model we created to predict the result of the given image then return the predict result.
Field
url : The image url for prediction

Response
{
	"predict_result" : "car",
}