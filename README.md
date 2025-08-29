# imageToExcel

## first make sure you have tesseract installed at
## ehleed tesseract-iig daraag gazar tatsan bh heregtei

C:\Program Files\Tesseract-OCR\tesseract.exe

## then you need to activate venv
## tegeed venv-iig ajiluulah heregtei

\imagetoexcel>"C:/Users/enkhamgalan.o/Downloads/for git/imagetoexcel/venv/Scripts/activate.bat"

## if you want to make one image into a spreadsheet
## neg image-iig spreadsheet bolgoh bol

python unified_spreadsheet_ocr.py input_spreadsheet.png out.xlsx --mongolian-clean

## if you want to turn one folder full of images into a single spreadsheet
## neg zuragaar duuren folder-iig spreadsheet bolgoh bol

python unified_spreadsheet_ocr.py ./input out_all_files.xlsx --mongolian-clean

## note: the images are joined together according to int so 1, 2, 3 will be in that order in the final spreadsheet. 
## however if any of the input images ends in a string then it follows modified date.

## note: zuraguud n 1, 2, 3 gesen daraallaaraa dagaad neg spreadsheet bolno. 
## gehdee hervee folder dotorh alivaa negen zurag n string bol modified date-iig dagana.

## if you feel that it's slow it's probably because you're using the cpu instead of the gpu. If your computer has a dedicated gpu then you need to first run paddle ocr with the gpu version then change the 'cpu' in code to 'gpu'. I don't have a gpu so I haven't tested this but it should be way faster.
## hervee udaan medregdej baival bodvol gpu-iin orond cpu ashiglaj bga bolhoor bh. Hervee computerd chin gpu bval ehleed paddle ocr-iig gpu-tai guilgeed tged ene kod dotorh 'cpu'-nuudiig 'gpu' bolgooroi. Nadad gpu bhgui blhoor shalgaj uzeegu ghdee bur hamaagu hurdan bh ystoi.

## In order to improve cyrillic recognition change these config values, I didn't experiment with them much, the config values are on the code, this is just a readme
## krill bichigiig ushuu sain taniulahiin tuld ene config utguudiig uurchluurei, bi neeh turshij uzej amjsangu, config value-nuud n code-n deeree bga shu, ene bol zugeer readme

# ---------- CONFIG ----------
THRESHOLD_RATIO = 0.5
PADDING = 4
LINE_WIDTH_MAX = 3
LINE_HEIGHT_FRAC = 0.92
LINE_THRESHOLD_RATIO = 0.6

H_PROJ_THRESH = 0.001
MIN_ROW_HEIGHT = 4
MARGIN = 1
TESSERACT_PSM = 7
TESS_LANG = "mon"
MIN_FG_RATIO = 0.001
MIN_ROW_PX = 3
