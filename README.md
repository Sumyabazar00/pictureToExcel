# imageToExcel

## if you want to make one image into a spreadsheet
## neg image-iig spreadsheet bolgoh bol

python unified_spreadsheet_ocr.py input_spreadsheet.png out.xlsx --mongolian-clean

## if you want to turn one folder full of images into a single spreadsheet
## neg zuragaar duuren folder-iig spreadsheet bolgoh bol

python unified_spreadsheet_ocr.py ./input out.xlsx --mongolian-clean

## note: the images are joined together according to int so 1, 2, 3 will be in that order in the final spreadsheet. 
## However if any of the input images ends in a string then it follows modified date.

## note: zuraguud n 1, 2, 3 gesen daraallaaraa dagaad neg spreadsheet bolno. 
## Gehdee hervee folder dotorh alivaa negen zurag n string bol modified date-iig dagana.

## if you feel slow it's probably because you're using the cpu instead of the gpu. If your computer has a dedicated gpu then you need to first run p
## Integrate with your tools

