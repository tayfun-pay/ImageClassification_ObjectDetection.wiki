Tayfun Pay, PhD

In this task, we are given 100+ images of same width and height, where each one of these images contain a cellphone. We are also given a file that contains the normalized x and y coordinates of the middle of the cellphone in each one of these images. Our task is to construct an object detector that finds the location of the cellphone with an error of at most 0.05 normalized distance away from the given center of the cellphone. 

This task can be divided into 3 parts:

## 1) Processing the Images. 

Each image is 490 by 326 pixels and it can be seen by simple observation that the largest cellphone can be encapsulated within an image of size 64 by 64. First, we located the center of the cellphone from the labeled data. Then we generated the four corner points of a square by moving along the x-axis and y-axis at +/-32 pixels. For example, if it is given that the center of the cellphone is located at point (100,100), then we will have (132,132), (132,68), (68,132) and (68,68) as the corner points of the square that encapsulates it. This process provided us with the Yes instances. Since there are so few cellphone images, 129 to be specific, we can look at what is "not" a cellphone more thoroughly. More importantly, there are much more shapes, curvatures and patterns of size 64 by 64 that are not a cellphone. Therefore, we will randomly select N number of 64 by 64 images, which do not fully contain the cellphone, from each one of the 129 original images. Our preliminary experiments showed that setting N=32 would suffice. 

This provided us with 129 images of size 64 by 64 labeled Yes and 4128 images of size 64 by 64 labeled No. We will utilize 2/3 of this data set for training (86 Yes and 2752 No) and the other 1/3 for testing (43 Yes and 1376 No). 

## 2) Deciding on Features, Training and Testing the Cellphone Classifier.

There are several things we can do at this point. We can use the images as is or transform them to gray scale and then employ edge detection or some other combination of feature detection routines. After our preliminary experiments, we decided to use a combination of gray-scale image + prewitt edge operator image. This yielded a total of 64 * 64 * 2 =  8192 features per image for the classifier to utilize.

We clearly have more features than samples. The usual suspect for a classifier in this scenario is a support vector machine, since they tend to perform well when there are more features than samples. We used the SVC class from sklearn.svm, which employs the rbf kernel by default. However, we also have the issue of having too few number of Yes instances compared to No instances, thus an imbalanced class distribution. Therefore, we cannot simply use the default hyper parameters of the support vector machine. Our preliminary experiments showed that if we increased the penalty parameter C of the error term from its default value of C=1 to C=100, we end up with a smaller margin and made fewer margin violations. This was necessary for us to be able to enclose the few Yes instance we have into their own region.
We should note that we did try to build a model with a data set that had a balanced class distribution, that is the same number of Yes and No instances, but its performance was very poor. 

We tested the classifier with the first, second and third 1/3 of the data set as testing instances, where the rest of the respective 2/3 of the data set was used for training purposes. We got the following results:

Classification report for classifier SVC(C=100, cache_size=200, class_weight=None, coef0=0.0,
  decision_function_shape=None, degree=3, gamma='auto', kernel='rbf',
  max_iter=-1, probability=True, random_state=0, shrinking=True, tol=0.001,
  verbose=False):

The first 1/3 for testing the other 2/3 for training

Accuracy = 0.999295278365

             precision    recall  f1-score   support
          0       1.00      1.00      1.00      1376
          1       1.00      0.98      0.99        43
----------------------------------------------------

The second 1/3 for testing, the other 2/3 for training

Accuracy = 0.996476391825

             precision    recall  f1-score   support
          0       1.00      1.00      1.00      1376
          1       0.95      0.93      0.94        43
----------------------------------------------------

The third 1/3 for testing, the other 2/3 for training

Accuracy = 0.99718111346

             precision    recall  f1-score   support
          0       1.00      1.00      1.00      1376
          1       0.93      0.98      0.95        43
----------------------------------------------------


## 3) Detecting a Cellphone in an Image.

We divided the given image of size 490 by 326 pixels into 1118=43*26 images of size 64 by 64 pixels through the process of shifting by 10 pixels 43 times on the x axis and shifting by 10 pixels 26 times on the y-axis. Then we converted all of these 1118 images into gray-scale image and then applied the prewitt edge operator. We queried the model with the gray-scale image + prewitt edge operator image of each one of these 1118 images. Then the center point of the one with the highest probability of being a cellphone was returned. 

We constructed 3 different models as in the previous section and used the original testing images to find the location of the cellphones. (They are the same exact models since we set the random_state=0).  We got the following results:

### i) Model 1
The first 1/3 for testing the other 2/3 for training and the first 1/3 of the original images for testing the detection algorithm.

( Name of the image file, given x, given y, probability of being a cellphone, found x, found y)

('87.jpg', 'x:', 0.2918, 'y:', 0.2883, 'p:', 0.99998191535106362, 0.29591836734693877, 0.29754601226993865)

('46.jpg', 'x:', 0.5224, 'y:', 0.4571, 'p:', 0.76573444952414693, 0.5204081632653061, 0.450920245398773)

('0.jpg', 'x:', 0.8306, 'y:', 0.135, 'p:', 0.98465984158129261, 0.826530612244898, 0.1441717791411043)

('34.jpg', 'x:', 0.2735, 'y:', 0.316, 'p:', 0.98657837772273527, 0.2755102040816326, 0.29754601226993865)

('18.jpg', 'x:', 0.6673, 'y:', 0.3466, 'p:', 0.99106851240926686, 0.6632653061224489, 0.3588957055214724)

('39.jpg', 'x:', 0.6102, 'y:', 0.3313, 'p:', 0.57261647088907541, 0.6224489795918368, 0.3282208588957055)

('124.jpg', 'x:', 0.7633, 'y:', 0.1687, 'p:', 0.98448068192899463, 0.7653061224489796, 0.17484662576687116)

('108.jpg', 'x:', 0.4857, 'y:', 0.4939, 'p:', 0.99998831816534861, 0.47959183673469385, 0.4815950920245399)

('31.jpg', 'x:', 0.6429, 'y:', 0.3252, 'p:', 0.99485919821409163, 0.6428571428571429, 0.3282208588957055)

('102.jpg', 'x:', 0.4551, 'y:', 0.6258, 'p:', 0.97438309554152125, 0.45918367346938777, 0.6349693251533742)

('17.jpg', 'x:', 0.5, 'y:', 0.5031, 'p:', 0.99998865486914323, 0.5, 0.5122699386503068)

('9.jpg', 'x:', 0.3673, 'y:', 0.2853, 'p:', 0.57867598024836209, 0.35714285714285715, 0.29754601226993865)

('16.jpg', 'x:', 0.5796, 'y:', 0.3282, 'p:', 0.95170409784447074, 0.5816326530612245, 0.3282208588957055)

('25.jpg', 'x:', 0.5673, 'y:', 0.2546, 'p:', 0.94565037892711068, 0.5612244897959183, 0.2668711656441718)

('29.jpg', 'x:', 0.2122, 'y:', 0.362, 'p:', 0.97204835300019166, 0.21428571428571427, 0.3588957055214724)

('127.jpg', 'x:', 0.2265, 'y:', 0.8988, 'p:', 0.12762127118709288, 0.25510204081632654, 0.8803680981595092)

('11.jpg', 'x:', 0.8143, 'y:', 0.6933, 'p:', 0.51822932297622037, 0.8061224489795918, 0.696319018404908)

('32.jpg', 'x:', 0.6408, 'y:', 0.1258, 'p:', 0.92882124652021214, 0.6428571428571429, 0.1441717791411043)

('133.jpg', 'x:', 0.2347, 'y:', 0.1994, 'p:', 0.98091284539435653, 0.21428571428571427, 0.20552147239263804)

('94.jpg', 'x:', 0.3388, 'y:', 0.4448, 'p:', 0.99999983362224298, 0.336734693877551, 0.450920245398773)

('55.jpg', 'x:', 0.3245, 'y:', 0.4663, 'p:', 0.71582186143455884, 0.3163265306122449, 0.4815950920245399)

('60.jpg', 'x:', 0.151, 'y:', 0.3589, 'p:', 0.15281648050096133, 0.19387755102040816, 0.3588957055214724)

('41.jpg', 'x:', 0.1837, 'y:', 0.727, 'p:', 0.94860364543025411, 0.17346938775510204, 0.7269938650306749)

('91.jpg', 'x:', 0.5041, 'y:', 0.2239, 'p:', 0.99617820520963263, 0.5, 0.2361963190184049)

('5.jpg', 'x:', 0.8469, 'y:', 0.2117, 'p:', 0.94230510551344737, 0.8469387755102041, 0.2361963190184049)

('44.jpg', 'x:', 0.1204, 'y:', 0.5399, 'p:', 0.9274688011529717, 0.11224489795918367, 0.5429447852760736)

('90.jpg', 'x:', 0.2673, 'y:', 0.5123, 'p:', 0.99488366070406375, 0.25510204081632654, 0.5122699386503068)

('59.jpg', 'x:', 0.3388, 'y:', 0.7147, 'p:', 0.9050794330356231, 0.336734693877551, 0.7269938650306749)

('23.jpg', 'x:', 0.4163, 'y:', 0.6196, 'p:', 0.982887349439452, 0.41836734693877553, 0.6042944785276073)

('35.jpg', 'x:', 0.4286, 'y:', 0.6319, 'p:', 0.8881625624987517, 0.41836734693877553, 0.6349693251533742)

('101.jpg', 'x:', 0.2, 'y:', 0.6503, 'p:', 0.99622352139456505, 0.19387755102040816, 0.6656441717791411)

('30.jpg', 'x:', 0.149, 'y:', 0.3742, 'p:', 0.95077411993081495, 0.15306122448979592, 0.3895705521472393)

('134.jpg', 'x:', 0.6265, 'y:', 0.4724, 'p:', 0.99998468349191449, 0.6428571428571429, 0.4815950920245399)

('125.jpg', 'x:', 0.8878, 'y:', 0.8374, 'p:', 0.96127524938923026, 0.8877551020408163, 0.8496932515337423)

('7.jpg', 'x:', 0.1184, 'y:', 0.1718, 'p:', 0.99999036164384492, 0.11224489795918367, 0.17484662576687116)

('24.jpg', 'x:', 0.8184, 'y:', 0.3037, 'p:', 0.99513416867384374, 0.826530612244898, 0.29754601226993865)

('105.jpg', 'x:', 0.5776, 'y:', 0.8436, 'p:', 0.92243920241016131, 0.5816326530612245, 0.8496932515337423)

('14.jpg', 'x:', 0.2163, 'y:', 0.365, 'p:', 0.98611717945710087, 0.21428571428571427, 0.3588957055214724)

('107.jpg', 'x:', 0.2327, 'y:', 0.4724, 'p:', 0.61778242828176233, 0.23469387755102042, 0.4815950920245399)

('1.jpg', 'x:', 0.8714, 'y:', 0.1718, 'p:', 0.99999661415193886, 0.8673469387755102, 0.17484662576687116)

('27.jpg', 'x:', 0.6245, 'y:', 0.3067, 'p:', 0.75384147059547979, 0.6224489795918368, 0.29754601226993865)

('13.jpg', 'x:', 0.3796, 'y:', 0.2761, 'p:', 0.88639861112975071, 0.37755102040816324, 0.2668711656441718)

('96.jpg', 'x:', 0.4714, 'y:', 0.8436, 'p:', 0.99998906832178891, 0.45918367346938777, 0.8496932515337423)

** Detected 43 out of 43 correctly with at most 0.05 normalized error. **

----------------------------------------------------------

### ii) Model 2

The second 1/3 for testing the other 2/3 for training and the second 1/3 of the original images for testing the detection algorithm.

( Name of the image file, given x, given y, probability of being a cellphone, found x, found y)

('51.jpg', 'x:', 0.2388, 'y:', 0.6012, 'p:', 0.97162887930161956, 0.23469387755102042, 0.6042944785276073)

('95.jpg', 'x:', 0.2551, 'y:', 0.3129, 'p:', 0.97796676004404592, 0.25510204081632654, 0.3282208588957055)

('84.jpg', 'x:', 0.7122, 'y:', 0.7117, 'p:', 0.97337837255291382, 0.7244897959183674, 0.7269938650306749)

('118.jpg', 'x:', 0.5286, 'y:', 0.4877, 'p:', 0.92341027580320845, 0.5204081632653061, 0.4815950920245399)

('115.jpg', 'x:', 0.7714, 'y:', 0.3252, 'p:', 0.9999999984819844, 0.7653061224489796, 0.3282208588957055)

('33.jpg', 'x:', 0.1122, 'y:', 0.3466, 'p:', 0.98358970755028596, 0.11224489795918367, 0.3588957055214724)

('58.jpg', 'x:', 0.8449, 'y:', 0.1564, 'p:', 0.8687399802059671, 0.8469387755102041, 0.17484662576687116)

('119.jpg', 'x:', 0.4837, 'y:', 0.4509, 'p:', 0.72182484417349824, 0.47959183673469385, 0.450920245398773)

('38.jpg', 'x:', 0.2612, 'y:', 0.8037, 'p:', 0.99296692853108459, 0.25510204081632654, 0.7883435582822086)

('8.jpg', 'x:', 0.6551, 'y:', 0.3466, 'p:', 0.95610951227334462, 0.6632653061224489, 0.3588957055214724)

('47.jpg', 'x:', 0.1878, 'y:', 0.1104, 'p:', 0.9970236852427482, 0.19387755102040816, 0.11349693251533742)

('131.jpg', 'x:', 0.7837, 'y:', 0.6503, 'p:', 0.99999825842929624, 0.7857142857142857, 0.6656441717791411)

('48.jpg', 'x:', 0.602, 'y:', 0.1135, 'p:', 0.8586014055936475, 0.6020408163265306, 0.11349693251533742)

('130.jpg', 'x:', 0.149, 'y:', 0.6442, 'p:', 0.98217618323514444, 0.15306122448979592, 0.6349693251533742)

('93.jpg', 'x:', 0.8061, 'y:', 0.2699, 'p:', 0.99999708883443517, 0.8061224489795918, 0.2668711656441718)

('50.jpg', 'x:', 0.4082, 'y:', 0.7791, 'p:', 0.99593713968702946, 0.41836734693877553, 0.7883435582822086)

('112.jpg', 'x:', 0.4327, 'y:', 0.8405, 'p:', 0.99999998414518332, 0.4387755102040816, 0.8496932515337423)

('121.jpg', 'x:', 0.2286, 'y:', 0.8712, 'p:', 0.99999930411946658, 0.23469387755102042, 0.8803680981595092)

('97.jpg', 'x:', 0.7571, 'y:', 0.4264, 'p:', 0.91996861739369828, 0.7653061224489796, 0.42024539877300615)

('120.jpg', 'x:', 0.8367, 'y:', 0.7147, 'p:', 0.99436645113907962, 0.826530612244898, 0.7269938650306749)

('99.jpg', 'x:', 0.3714, 'y:', 0.5307, 'p:', 0.99999994830773631, 0.37755102040816324, 0.5429447852760736)

('82.jpg', 'x:', 0.598, 'y:', 0.1258, 'p:', 0.97730643584138388, 0.6020408163265306, 0.1441717791411043)

('54.jpg', 'x:', 0.6837, 'y:', 0.7485, 'p:', 0.97286827600926984, 0.6836734693877551, 0.7576687116564417)

('74.jpg', 'x:', 0.2531, 'y:', 0.2117, 'p:', 0.99999999660935146, 0.25510204081632654, 0.20552147239263804)

('NO  ', '78.jpg')
('78.jpg', 'x:', 0.7551, 'y:', 0.4847, 'p:', 0.62518539936626394, 0.7857142857142857, 0.696319018404908)

('128.jpg', 'x:', 0.6939, 'y:', 0.2975, 'p:', 0.99999989626006014, 0.7040816326530612, 0.29754601226993865)

('83.jpg', 'x:', 0.5837, 'y:', 0.2117, 'p:', 0.99337656269536434, 0.5816326530612245, 0.20552147239263804)

('75.jpg', 'x:', 0.7796, 'y:', 0.7454, 'p:', 0.99998639207927154, 0.7857142857142857, 0.7576687116564417)

('37.jpg', 'x:', 0.849, 'y:', 0.6626, 'p:', 0.97205182979366889, 0.8469387755102041, 0.6656441717791411)

('86.jpg', 'x:', 0.2347, 'y:', 0.2209, 'p:', 0.99999992382437708, 0.23469387755102042, 0.20552147239263804)

('45.jpg', 'x:', 0.8857, 'y:', 0.4387, 'p:', 0.63864385716129823, 0.8877551020408163, 0.450920245398773)

('110.jpg', 'x:', 0.5592, 'y:', 0.5767, 'p:', 0.99999988710592802, 0.5612244897959183, 0.5736196319018405)

('113.jpg', 'x:', 0.5163, 'y:', 0.5, 'p:', 0.9999984413341616, 0.5204081632653061, 0.5122699386503068)

('61.jpg', 'x:', 0.3347, 'y:', 0.3436, 'p:', 0.98544115543902644, 0.336734693877551, 0.3282208588957055)

('100.jpg', 'x:', 0.8204, 'y:', 0.8558, 'p:', 0.98921162642696181, 0.8673469387755102, 0.8496932515337423)

('132.jpg', 'x:', 0.2878, 'y:', 0.4448, 'p:', 0.96753836817535588, 0.2755102040816326, 0.450920245398773)

('12.jpg', 'x:', 0.1857, 'y:', 0.8589, 'p:', 0.99342000522948837, 0.19387755102040816, 0.8496932515337423)

('129.jpg', 'x:', 0.1898, 'y:', 0.2669, 'p:', 0.99999554036682392, 0.19387755102040816, 0.2668711656441718)

('6.jpg', 'x:', 0.3531, 'y:', 0.7791, 'p:', 0.98776406661365979, 0.35714285714285715, 0.7883435582822086)

('76.jpg', 'x:', 0.8143, 'y:', 0.7086, 'p:', 0.99999747325467192, 0.8061224489795918, 0.696319018404908)

('89.jpg', 'x:', 0.2714, 'y:', 0.362, 'p:', 0.99999998134943235, 0.2755102040816326, 0.3588957055214724)

('NO  ', '117.jpg')
('117.jpg', 'x:', 0.649, 'y:', 0.2239, 'p:', 0.53373668684574538, 0.6632653061224489, 0.450920245398773)

('85.jpg', 'x:', 0.1857, 'y:', 0.2546, 'p:', 0.98061494122546566, 0.19387755102040816, 0.2668711656441718)

** Detected 41 out of 43 correctly with at most 0.05 normalized error. **

----------------------------------------------------------

### iii) Model 3

The third 1/3 for testing the other 2/3 for training and the third 1/3 of the original images for testing the detection algorithm.

( Name of the image file, given x, given y, probability of being a cellphone, found x, found y)

('22.jpg', 'x:', 0.202, 'y:', 0.5736, 'p:', 0.9553830964833907, 0.19387755102040816, 0.5736196319018405)

('15.jpg', 'x:', 0.2959, 'y:', 0.8957, 'p:', 0.81482347980670433, 0.29591836734693877, 0.8803680981595092)

('116.jpg', 'x:', 0.451, 'y:', 0.7914, 'p:', 0.99999869081897808, 0.45918367346938777, 0.7883435582822086)

('88.jpg', 'x:', 0.3184, 'y:', 0.3252, 'p:', 0.92693332923213079, 0.336734693877551, 0.3282208588957055)

('42.jpg', 'x:', 0.7592, 'y:', 0.8129, 'p:', 0.98206668992424229, 0.7653061224489796, 0.8190184049079755)

('36.jpg', 'x:', 0.8388, 'y:', 0.7515, 'p:', 0.98950863326019411, 0.8469387755102041, 0.7576687116564417)

('66.jpg', 'x:', 0.8163, 'y:', 0.5429, 'p:', 0.99533422404548078, 0.8061224489795918, 0.5429447852760736)

('79.jpg', 'x:', 0.7143, 'y:', 0.4509, 'p:', 0.99663982920415817, 0.7244897959183674, 0.450920245398773)

('104.jpg', 'x:', 0.7388, 'y:', 0.2546, 'p:', 0.99698801997917019, 0.7448979591836735, 0.2668711656441718)

('81.jpg', 'x:', 0.498, 'y:', 0.8681, 'p:', 0.94071141906648126, 0.5204081632653061, 0.8803680981595092)

('77.jpg', 'x:', 0.4408, 'y:', 0.5061, 'p:', 0.99665895599333454, 0.4387755102040816, 0.5122699386503068)

('126.jpg', 'x:', 0.449, 'y:', 0.227, 'p:', 0.97526351299979741, 0.45918367346938777, 0.2361963190184049)

('52.jpg', 'x:', 0.5429, 'y:', 0.2822, 'p:', 0.99086672917601248, 0.5408163265306123, 0.2668711656441718)

('68.jpg', 'x:', 0.0959, 'y:', 0.135, 'p:', 0.94079811297704374, 0.09183673469387756, 0.1441717791411043)

('4.jpg', 'x:', 0.6653, 'y:', 0.6104, 'p:', 0.98508737499015964, 0.6632653061224489, 0.6042944785276073)

('72.jpg', 'x:', 0.6837, 'y:', 0.3712, 'p:', 0.98272559133581761, 0.6836734693877551, 0.3588957055214724)

('122.jpg', 'x:', 0.2204, 'y:', 0.8098, 'p:', 0.90882758584498102, 0.23469387755102042, 0.8190184049079755)

('57.jpg', 'x:', 0.8857, 'y:', 0.6227, 'p:', 0.99999479775576194, 0.8877551020408163, 0.6349693251533742)

('69.jpg', 'x:', 0.2429, 'y:', 0.6871, 'p:', 0.97368401305898444, 0.23469387755102042, 0.696319018404908)

('20.jpg', 'x:', 0.3449, 'y:', 0.7822, 'p:', 0.97707426818348442, 0.35714285714285715, 0.7883435582822086)

('NO  ', '123.jpg')
('123.jpg', 'x:', 0.4714, 'y:', 0.5307, 'p:', 0.29266868193830337, 0.6020408163265306, 0.450920245398773)

('109.jpg', 'x:', 0.8143, 'y:', 0.2607, 'p:', 0.95724566109521236, 0.8061224489795918, 0.2668711656441718)

('40.jpg', 'x:', 0.6878, 'y:', 0.635, 'p:', 0.99723508798874749, 0.6836734693877551, 0.6349693251533742)

('80.jpg', 'x:', 0.7673, 'y:', 0.2761, 'p:', 0.9889177317444412, 0.7653061224489796, 0.2668711656441718)

('43.jpg', 'x:', 0.6673, 'y:', 0.3865, 'p:', 0.99339092170941989, 0.6632653061224489, 0.3895705521472393)

('71.jpg', 'x:', 0.851, 'y:', 0.7331, 'p:', 0.99999957562623087, 0.8469387755102041, 0.7269938650306749)

('64.jpg', 'x:', 0.2694, 'y:', 0.8344, 'p:', 0.97620013863467925, 0.2755102040816326, 0.8496932515337423)

('67.jpg', 'x:', 0.0449, 'y:', 0.8313, 'p:', 0.20588618701884867, 0.07142857142857142, 0.8190184049079755)

('106.jpg', 'x:', 0.6694, 'y:', 0.3804, 'p:', 0.99149633146530114, 0.6836734693877551, 0.3895705521472393)

('92.jpg', 'x:', 0.6408, 'y:', 0.7055, 'p:', 0.9877025206733433, 0.6224489795918368, 0.696319018404908)

('114.jpg', 'x:', 0.8, 'y:', 0.6779, 'p:', 0.98002742704363943, 0.8061224489795918, 0.696319018404908)

('103.jpg', 'x:', 0.249, 'y:', 0.7699, 'p:', 0.88807210657674474, 0.25510204081632654, 0.7576687116564417)

('26.jpg', 'x:', 0.2551, 'y:', 0.7393, 'p:', 0.86854377055659748, 0.25510204081632654, 0.7576687116564417)

('111.jpg', 'x:', 0.4571, 'y:', 0.7209, 'p:', 0.98853283185742735, 0.45918367346938777, 0.7269938650306749)

('63.jpg', 'x:', 0.3, 'y:', 0.8374, 'p:', 0.71527231631324628, 0.29591836734693877, 0.8190184049079755)

('3.jpg', 'x:', 0.6857, 'y:', 0.6933, 'p:', 0.99998998453302768, 0.6836734693877551, 0.696319018404908)

('49.jpg', 'x:', 0.8653, 'y:', 0.6442, 'p:', 0.96837104123896933, 0.8877551020408163, 0.6656441717791411)

('NO  ', '62.jpg')
('62.jpg', 'x:', 0.1531, 'y:', 0.2454, 'p:', 0.56481055189845042, 0.3163265306122449, 0.6656441717791411)

('NO  ', '53.jpg')
('53.jpg', 'x:', 0.3347, 'y:', 0.0767, 'p:', 0.11525618198008469, 0.35714285714285715, 0.4815950920245399)

('10.jpg', 'x:', 0.4918, 'y:', 0.4356, 'p:', 0.77127907033213594, 0.47959183673469385, 0.42024539877300615)

('73.jpg', 'x:', 0.4755, 'y:', 0.5368, 'p:', 0.99999395828024673, 0.47959183673469385, 0.5429447852760736)

('70.jpg', 'x:', 0.4224, 'y:', 0.2454, 'p:', 0.9999986402464871, 0.41836734693877553, 0.2361963190184049)

('98.jpg', 'x:', 0.5469, 'y:', 0.8037, 'p:', 0.97815090586610842, 0.5612244897959183, 0.8190184049079755)

**Detected 40 out of 43 correctly with at most 0.05 normalized error. **

----------------------------------------------------------

Of course, more images of cellphones would improve these models. Furthermore, one can employ local-search on the top-k highest predicted images of being a cellphone to fine tune the location and possibly catch false positives, given that the predictor is excellent. 

At last, we should note that you probably won't get the same exact results since the No instances are randomly selected, but we tried it with 4 different sets of No instances with very similar results.
