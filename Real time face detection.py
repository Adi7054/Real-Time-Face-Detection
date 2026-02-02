import cv2 as cv
haar=cv.CascadeClassifier(cv.data.haarcascades+"haarcascade_frontalface_default.xml")
capture=cv.VideoCapture(0)
while True:
    ret,frame=capture.read()
    if ret==False:
        continue
    gray=cv.cvtColor(frame,cv.COLOR_BGR2GRAY)
    face=haar.detectMultiScale(gray,1.1,5)
    print(f"Number of faces={len(face)}")
    for(x,y,w,h) in face:
        cv.rectangle(frame,(x,y),(x+w,y+h),(0,0,255),2)
    cv.imshow('Detected',frame)
    if cv.waitKey(1)&0xFF==ord('q'):
        break
capture.release()
cv.destroyAllWindows()