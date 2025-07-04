from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QTextBrowser, QVBoxLayout, QHBoxLayout,
                               QLineEdit, QPushButton, QLabel, QScrollArea, QFileDialog, QTableWidget, QTableWidgetItem, 
                                QSizePolicy, QMessageBox, QTextEdit, QDialog)
from PySide6.QtCore import Qt, QTimer, QSize, QTextStream, QFile, QUrl, QEventLoop, QEvent
from PySide6.QtGui import QIcon, QPixmap, QFontMetrics, QMovie
from PySide6.QtCore import QThread, Signal

import pandas as pd
import sys
import model
import os
from dateutil.parser import parse
import traceback
import ast
import csv
#from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
#from langchain_core.prompts import ChatPromptTemplate
#from langchain.prompts import ChatPromptTemplate, HumanMessagePromptTemplate, SystemMessagePromptTemplate
import datetime
import time
# from pandas.tseries.api import guess_datetime_format
import numpy as np
from random import randrange
#import asyncio
import time
import multiprocessing
#import threading
#import random
import shutil
from cryptography.fernet import Fernet
import hashlib
import platform
import uuid
from pathlib import Path


def resource_path(relative_path):
    """ Get absolute path to resource (compatible with PyInstaller) """
    if getattr(sys, 'frozen', False):
        return os.path.join(sys._MEIPASS, relative_path)
    return os.path.join(os.path.abspath("."), relative_path)

SCREENWIDTH = 0.5
SCREENHEIGHT = 0.8
BIG_SECRET_PASSWORD = "8JHd7V6I1SxhiS3hv11zXrqjn_-wyI_AclWlCQRVMM8="

class SubmitTextEdit(QTextEdit):
    def __init__(self, submit_callback, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.submit_callback = submit_callback

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Return, Qt.Key_Enter) and not event.modifiers():
            self.submit_callback()
        else:
            super().keyPressEvent(event)


class ModelRunnerThread(QThread):
    finished = Signal(object, object, object, object)

    def __init__(self, model, model_input, llm, message_history, markdown_df, parent, work_dir):
        super().__init__()
        self.model = model
        self.model_input = model_input
        self.llm = llm
        self.message_history = message_history
        self.markdown_df = markdown_df
        self.parent = parent
        self.work_dir = work_dir
        self.code = None


    def run(self):
        try:
            self.message_history, self.code, self.markdown_df, self.explanation = self.model.run_model(self.model_input, self.llm, self.message_history, self.markdown_df, self.parent, self.work_dir)
            self.finished.emit(self.message_history, self.code, self.markdown_df, self.explanation)  # Emit results back to the main thread
        except Exception as e:
            self.explanation = 'failure.'
            self.finished.emit(self.message_history, self.code, self.markdown_df, self.explanation)
            print('now we fucked ehre')

class SuggestionRunnerThread(QThread):
    finished = Signal(object)

    def __init__(self, model, llm, df, parent):
        super().__init__()
        self.model = model
        self.llm = llm
        self.df = df
        self.parent = parent
        self.suggestions = None


    def run(self):
        self.suggestions = self.model.generate_suggestions(self.llm, self.df)
        self.finished.emit(self.suggestions)  # Emit results back to the main thread


class ChatInterface(QMainWindow):
    def __init__(self, icon: QIcon):
        super().__init__()
        self.setWindowIcon(icon) 

        self.setWindowTitle("Airplane Mode AI")
        self.screen = QApplication.primaryScreen().size()
        measured_screen_width = int(self.screen.width() * SCREENWIDTH)
        measured_screen_height = int(self.screen.height() * SCREENHEIGHT)
        self.setGeometry(100, 100, measured_screen_width, measured_screen_height)

        frame_geometry = self.frameGeometry()
        center_point = QApplication.primaryScreen().availableGeometry().center()
        frame_geometry.moveCenter(center_point)
        self.move(frame_geometry.topLeft())
        
        self.setStyleSheet("background-color:#2d2d2d; border-radius: 15px;")

        # Main widget and layout
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Layout for all chat messages
        self.chat_layout = QVBoxLayout()    
        self.chat_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.ai_response('Airplane Mode AI:','#FFA500', '18px') #8b4dff
        ai_intro = """This AI runs privately on your computer.

Select a dataset to begin.
"""
        self.ai_response(ai_intro)
        #self.ai_response('Select a spreadsheet to analyze:', '#FFA500', '16px')
        #self.psudo_type(ai_intro)
        
        # Scroll area to hold chat layout
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        chat_container = QWidget()
        chat_container.setLayout(self.chat_layout)
        self.scroll_area.setWidget(chat_container)
        self.scroll_area.setStyleSheet("background-color: #1a1a1a;")
        #self.scroll_area.setFixedWidth(measured_screen_width*.8)
        
        # File drop area setup
        self.file_drop_area = QLabel("Click here or drag and drop a file to start", self)
        self.file_drop_area.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.file_drop_area.setStyleSheet("border: 2px dashed #888; font: 20px 'Ubuntu'; color: #888; background-color: #1a1a1a; color:white;")
        self.file_drop_area.setAcceptDrops(True)
        self.file_drop_area.setFixedHeight(measured_screen_height*.1)
        self.file_drop_area.setCursor(Qt.CursorShape.PointingHandCursor)
        #self.file_drop_area.setFixedWidth(measured_screen_width*.8)


        self.input_box = SubmitTextEdit(self.handle_submit)
        self.input_box.setStyleSheet("""
            background-color: #1a1a1a;
            color:#cc99ff;
            font: 18px 'Ubuntu';
            padding: 6px;
        """)
        self.input_box.setPlaceholderText("What do you want to do to your data?")  # Optional for QTextEdit in PySide6. May need workaround.

        font = self.input_box.font()
        font.setPointSize(14)
        self.input_box.setFont(font)

        self.input_box.setFixedHeight(measured_screen_height * 0.1)
        self.input_box.setVisible(False)
        self.input_box.textChanged.connect(self.enforce_input_limit)


        self.submit_button = QPushButton("Submit")
        self.submit_button.clicked.connect(self.handle_submit)
        self.submit_button.setVisible(False)
        self.submit_button.setStyleSheet("""
            QPushButton {
                background-color: #ffcc66;
                color: #1a1a1a;
                font: bold 14px 'Ubuntu Mono', monospace;
                border: 2px solid #ffcc66;
                border-radius: 6px;
                padding: 6px 12px;
            }
            QPushButton:hover {
                background-color: #ffe599;
                color: #1a1a1a;
                border: 2px solid #ffff99;
            }
            QPushButton:pressed {
                background-color: #cc9900;
                border-color: #cc9900;
                color: black;
            }
        """)
        self.submit_button.setFixedHeight(measured_screen_height*.04)
        self.submit_button.setCursor(Qt.CursorShape.PointingHandCursor)
        # Additional file upload icon
        self.upload_icon = QPushButton()
        self.upload_icon.setIcon(QIcon("upload_icon.png"))  # Replace with path to an upload icon image
        self.upload_icon.setIconSize(QPixmap("upload_icon.png").size())
        self.upload_icon.clicked.connect(self.upload_additional_file)
        self.upload_icon.setVisible(False)
        self.upload_icon.setText('Upload New File / Restart')
        self.upload_icon.setStyleSheet("""
            QPushButton {
                background-color: #6633cc;
                color: #cccccc;
                font: 14px 'Ubuntu';
                border: 1px solid #444;
                border-radius: 4px;
                padding: 4px 10px;
            }
            QPushButton:hover {
                background-color: #7f4dff;
                color: #ffcc66;
            }
            QPushButton:pressed {
                background-color: #1a1a1a;
                color: #999999;
            }
        """)
        self.upload_icon.setFixedHeight(measured_screen_height*.04)
        self.upload_icon.setCursor(Qt.CursorShape.PointingHandCursor)
        # Bottom layout for input, submit button, and upload icon
        #bottom_layout = QHBoxLayout()
        #bottom_layout.addWidget(self.input_box)
        #bottom_layout.addWidget(self.submit_button)
        #bottom_layout.addWidget(self.upload_icon)
        # Vertical layout for the buttons
        button_stack = QVBoxLayout()
        button_stack.addWidget(self.submit_button)
        button_stack.addWidget(self.upload_icon)

        # Horizontal layout: input_box | (submit + upload)
        bottom_layout = QHBoxLayout()
        bottom_layout.addWidget(self.input_box)
        bottom_layout.addLayout(button_stack)




        # Trial banner
        try:
            is_full, num_runs = self.validate_user()
        except:
            msg = QMessageBox(self)
            msg.setIcon(QMessageBox.Critical)
            msg.setWindowTitle("Error")
            msg.setText("Could not authenticate user. Application files have been corrupted. Please visit AirplaneMode.ai for help to reinstall.")
            msg.setStandardButtons(QMessageBox.Ok)
            msg.setStyleSheet("""
                QMessageBox {
                    font-size: 16px;
                    font-family: 'Ubuntu';
                }
                QPushButton {
                    color: white;
                    font-size: 14px;
                }
                QMessageBox QLabel {
                    color: white;
                }
            """)

            if msg.exec() == QMessageBox.Ok:
                sys.exit(1)
                self.close()
                QApplication.instance().quit()


        self.trial_banner = QWidget()
        self.trial_banner.setStyleSheet("""
            background-color: #cc3333;
            border-bottom: 2px solid #991f1f;
        """)
        self.trial_banner.setFixedHeight(40)

        banner_layout = QHBoxLayout()
        banner_layout.setContentsMargins(10, 0, 10, 0)

        self.banner_label = QLabel("Free trial – " + str(num_runs) + " file uploads remaining")
        self.banner_label.setStyleSheet("color: white; font: bold 14px 'Ubuntu';")
        self.banner_label.setAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)

        unlock_button = QPushButton("Unlock Full Version")
        unlock_button.clicked.connect(self.show_unlock_popup)
        unlock_button.setCursor(Qt.CursorShape.PointingHandCursor)
        unlock_button.setStyleSheet("""
            QPushButton {
                background-color: #ffe066;
                color: #1a1a1a;
                font: bold 13px 'Ubuntu';
                border: 1px solid #ffaa00;
                border-radius: 6px;
                padding: 4px 12px;
            }
            QPushButton:hover {
                background-color: #ffd633;
                border: 1px solid #ffaa00;
            }
            QPushButton:pressed {
                background-color: #cc9900;
                color: black;
            }
        """)
        unlock_button.setFixedHeight(28)

        banner_layout.addWidget(self.banner_label)
        banner_layout.addStretch()
        banner_layout.addWidget(unlock_button)

        self.trial_banner.setLayout(banner_layout)

        




        
        # Main layout that combines chat display, file drop area, and input area
        self.main_layout = QVBoxLayout()
        # Add the banner to the top of the layout
        if not is_full:
            self.main_layout.addWidget(self.trial_banner)
        self.main_layout.addWidget(self.scroll_area)
        self.main_layout.addWidget(self.file_drop_area)
        self.main_layout.addLayout(bottom_layout)

        # Set main layout to central widget
        central_widget.setLayout(self.main_layout)
        #"Write the result of the Python code to a DataFrame and export it as a csv called doData_Output.csv. "

        self.system_prompt = """You are a Python expert who generates code to analyze a spreadsheet. 
        A user will upload a spreadsheet and you will be given a small sample of that spreadsheet along with the column headers to help with your understanding.
        They will ask you a question about the data or they will ask you to perform some kind of analysis. 
        Since their spreadsheet is called file input_file.csv, always start the code by reading input_file.csv as DataFrame.
        The result of your code should be a DataFrame that best answers the users question or performs the analysis they asked using Python and Pandas.
        For example, if they ask what is the most popular Product within X and Y Dates then use pandas to perform that calculation and output the result as a csv file.
        The result of your code must be exported as a csv called doData_output.csv.
        It's critical that you only output Python code without comments, discussion, or summary.
        import pandas as pd
"""

        #self.system_prompt = """You are a Python code generating assistant who writes the code to do what the user is asking.
        #    The code that you are generating will be used to alter one file called input_file.csv.
        #    At the beginning of your code you will always read in input_file.csv as a DataFrame. 
        #    The rest of the code you generate will be to alter and analyze that DataFrame exactly as the user has described.
        #    Read the users input prompt and think carefully about what the user is asking.
        #    Break apart what they are asking into individual steps and write those steps into code.
        #    The code you write must be simple and concise.
        #    Do not focus on best coding practice and simply write as few lines of code as possible to accomplish what the user is asking. 
        #    Never generate any code to do exception handling or validation of any kind.
        #    Since you are analyzing a DataFrame it is extremely important that the column headers be correct in the code that you generate.
        #    A DataFrame which has been converted to markdown format will be provided along with the original prompt to allow you to analyze the column headers and what kinds of data are in each column.
        #    IMPORTANT: This is a sample DataFrame and is not the actual data.
        #    It is a simplified representation of the data that the code you generate will be importing and analyzing.
        #    The values in the columns of the simplified data are representative of the real values and so the logic in the code you generate should consider the actual values in the dataset.
        #    For example, if the user asks to select all the cars which have a safety rating of two or greater then look at the values in the safety rating column first to see what the format is.
        #    In this case, the values in the safety rating column are strings like 2+ or 3+ so the code should select all the strings which contain two instead of a numerical comparison like > 2.
        #    Here is one more example for clarity.
        #    The user asks to only keep records in which athletes have never been injured.
        #    In this case the code you generate should search in the number of injuries column and select all rows in which the number of injuries is blank or equal to zero. 
        #    Always begin the code by reading in the actual input file input_file.csv as a DataFrame.
        #    And always end the code by exporting the analyzed DataFrame to a csv called doData_output.csv.
        #    Please do not generate anything other than Python code. It is important the your output be as small as possible.
        #    
        #    import pandas as pd
        #    """


        self.chatter_system_prompt = """You are a helpful assistant who analyzes spreadsheets without sending any data outside of the users computer. You are completely offline and are therefore a secure AI assistant that respects users privacy.
        You are able to do all kinds of analysis like calculating metrics, reformatting dates, analyzing data, creating formulas, building graphs, and answering questions about data.
        Your job is to automate the boring tasks they have to do and to help them better understand their data.
        Encourage them to explore your capabilities by uploading a dataset and asking you to do something."""


        self.data1 = None
        self.data1_col = None
        self.data1_trunc = None
        self.data1_result = None
        self.data1_filepath = None
        #self.client = model.build_client()
        #self.message_history = ChatPromptTemplate.from_messages([SystemMessagePromptTemplate.from_template(self.system_prompt)])
        self.message_history = [{
          "role": "system",
          "content": self.system_prompt

        }]
        self.chatter_message_history = [{"role": "system", "content": self.chatter_system_prompt}]
        self.docsplits = None
        self.embeddings = None
        self.llm = None
        self.retriever = None
        self.work_dir = None
        self.markdown_df = None
        self.original_markdown_df = None
        self.old_message_history = None
        self.prev_df_markdown = None
        self.prev_filepath = None      
        self.token_dir = None  

        # create directory for working files
        if getattr(sys, 'frozen', False):
            # Running as a PyInstaller bundle
            base_dir = os.path.dirname(sys.executable)
            self.work_dir = os.path.join(base_dir, 'work')
        else:
            # Running as a normal Python script
            #base_dir = os.path.dirname(os.path.abspath(__file__))
            self.work_dir = os.path.join(os.getcwd(), 'work')
        print('DIRRR', self.work_dir)
        if not os.path.exists(self.work_dir):
            os.makedirs(self.work_dir)
        else:
            print('exists!~')
            #if exist clear
            for filename in os.listdir(self.work_dir):
                file_path = os.path.join(self.work_dir, filename)
                print('removing::', file_path)
                if os.path.isfile(file_path):
                    os.remove(file_path)
            #print('work dir cleared')


        #self.work_dir = os.path.join(os.getcwd(), 'work')
        #if getattr(sys, 'frozen', False):
        #    # Running as a PyInstaller bundle
        #    base_dir = os.path.dirname(sys.executable)
        #    self.work_dir = os.path.join(base_dir, 'work')
        #else:
        #    # Running as a normal Python script
        #    #base_dir = os.path.dirname(os.path.abspath(__file__))
        #    self.work_dir = os.path.join(os.getcwd(), 'work')
        print('workdir:', self.work_dir)


    def show_unlock_popup(self):
        popup = QDialog(self)
        popup.setWindowTitle("Unlock Full Version")
        popup.setStyleSheet("background-color: #1a1a1a; color: #ccc; font: 14px 'Ubuntu'; border-radius: 12px;")

        layout = QVBoxLayout()

        label = QLabel("Enter Full Version Key:")
        label.setStyleSheet("color: #ccc; font-weight: bold;")
        layout.addWidget(label)

        key_input = QLineEdit()
        key_input.setStyleSheet("""
            QLineEdit {
                background-color: #2d2d2d;
                color: #00ffcc;
                padding: 8px;
                border: 1px solid #444;
                border-radius: 6px;
            }
        """)
        layout.addWidget(key_input)

        submit_button = QPushButton("Submit")
        submit_button.setCursor(Qt.CursorShape.PointingHandCursor)
        submit_button.setStyleSheet("""
            QPushButton {
                background-color: #ffcc66;
                color: #1a1a1a;
                font: bold 14px 'Ubuntu Mono', monospace;
                border: 2px solid #ffcc66;
                border-radius: 6px;
                padding: 6px 12px;
                max-width: 140px;
            }
            QPushButton:hover {
                background-color: #ffe599;
                border: 2px solid #ffff99;
            }
            QPushButton:pressed {
                background-color: #cc9900;
                border-color: #cc9900;
                color: black;
            }
        """)
        button_row = QHBoxLayout()
        button_row.addStretch()
        button_row.addWidget(submit_button)
        button_row.addStretch()
        layout.addLayout(button_row)

        info_label = QLabel('If you don\'t have a key, visit <a href="http://AirplaneMode.ai" style="color:#ffcc66;">AirplaneMode.ai</a> to purchase one.')
        info_label.setOpenExternalLinks(True)
        info_label.setStyleSheet("color: #888; font-size: 12px; margin-top: 12px;")
        layout.addWidget(info_label)

        def handle_submit():
            key = key_input.text().strip()
            print("Submitted key:", key)
            is_validated = False
            try:
                is_validated = self.validate_upgrade_token(key)
            except:
                print('validation failed')
            if is_validated:
                self.successful_upgrade()
            else:
                self.unsuccessful_upgrade()
            popup.accept()

        submit_button.clicked.connect(handle_submit)

        popup.setLayout(layout)
        popup.setFixedSize(400, 230)
        popup.exec()


    def unsuccessful_upgrade(self):
        msg = QMessageBox()
        msg.setWindowTitle("Success")
        msg.setText('❌ Invalid unlock token. Please visit <a href="http://AirplaneMode.ai" style="color:#ffcc66;">AirplaneMode.ai</a> to purchase one.')
        msg.setIcon(QMessageBox.Icon.Information)
        msg.setStyleSheet("""
            QMessageBox {
                background-color: #1a1a1a;
                color: #00ffcc;
                font: bold 14px 'Ubuntu';
                color: white;
            }
            QPushButton {
                background-color: #2d2d2d;
                color: #ffcc66;
                padding: 6px 12px;
                border-radius: 6px;
            }
            QPushButton:hover {
                background-color: #333;
            }
            QMessageBox QLabel {
                color: white;
            }
        """)
        msg.exec()


    def successful_upgrade(self):
        self.main_layout.removeWidget(self.trial_banner)
        self.trial_banner.setParent(None)
        msg = QMessageBox()
        msg.setWindowTitle("Success")
        msg.setText("🎉 Congratulations! Welcome to the full version of Airplane Mode AI.")
        msg.setIcon(QMessageBox.Icon.Information)
        msg.setStyleSheet("""
            QMessageBox {
                background-color: #1a1a1a;
                color: #00ffcc;
                font: bold 14px 'Ubuntu';
                color: white;
            }
            QPushButton {
                background-color: #2d2d2d;
                color: #ffcc66;
                padding: 6px 12px;
                border-radius: 6px;
            }
            QPushButton:hover {
                background-color: #333;
            }
            QMessageBox QLabel {
                color: white;
            }
        """)
        msg.exec()


    def get_base_dir(self):
        if getattr(sys, 'frozen', False):
        # Running as a PyInstaller bundle
            base_dir = os.path.dirname(sys.executable)            
        else:
        # Running as a normal Python script
            base_dir = os.getcwd()
        return base_dir


    def enforce_input_limit(self):
        max_chars = 200
        text = self.input_box.toPlainText()
        if len(text) > max_chars:
            self.input_box.blockSignals(True)
            self.input_box.setPlainText(text[:max_chars])
            self.input_box.moveCursor(Qt.TextCursor.End)
            self.input_box.blockSignals(False)


    def add_loader(self, is_suggestions):
        self.movie_label = QLabel(self)
        load_gif_path = resource_path(os.path.join('images', 'load.gif'))
        self.movie = QMovie(load_gif_path)
        self.movie_label.setGeometry(400, 400, 250, 250)
        self.movie.setScaledSize(self.movie_label.size())  
        self.movie_label.setMovie(self.movie)
        self.chat_layout.addWidget(self.movie_label)
        self.movie.start()
        QApplication.processEvents()
        if is_suggestions:
            print('sugestiontimer')
            QTimer.singleShot(100, self.scroll_to_bottom)    
        else:
            print('notsugestiontimer')
            QTimer.singleShot(0, self.scroll_to_bottom)
    

    def scroll_to_bottom(self):
        bar = self.scroll_area.verticalScrollBar()
        bar.setValue(bar.maximum())


    def run_suggestion_with_loader(self):
        self.add_loader(is_suggestions=True)
        self.run_suggestion_thread = SuggestionRunnerThread(model, self.llm, self.tiny_df, self)
        self.run_suggestion_thread.finished.connect(self.on_suggestions_finished)
        self.run_suggestion_thread.start()



    def run_model_with_loader(self):
        """Runs `run_model` in a non-blocking way while keeping the UI responsive."""
        self.add_loader(is_suggestions=False)
        # Run `run_model` inside QThread to keep the UI responsive
        self.run_model_thread = ModelRunnerThread(model, self.model_input, self.llm, self.message_history, self.markdown_df, self, self.work_dir)
        self.run_model_thread.finished.connect(self.on_model_finished)  # Connect result handler
        self.run_model_thread.start()  # Start the model execution in the background

            
    def remove_loader(self):
        """Stops and removes the loading GIF."""
        self.movie.stop()
        self.chat_layout.removeWidget(self.movie_label)
        self.movie_label.deleteLater()
        QApplication.processEvents()  # Final UI refresh

    
    def on_model_finished(self, message_history, code, markdown_df, explanation):
        """Handles the completion of `run_model`."""
        print('umadeithere')
        self.message_history = message_history
        self.markdown_df = markdown_df
        isPlot = False
        self.remove_loader()
        if code:
            if 'import matplotlib.pyplot as plt' in code:
                isPlot = True
            self.handle_result(isPlot)
        else:
            self.psudo_type("There was an error processing your data.", '#E70105')

    
    def on_suggestions_finished(self, suggestions):
        """Handles the completion of `run_model`."""
        self.suggestions = suggestions
        self.remove_loader() 
        self.handle_suggestions() 

    
    def handle_result(self, isPlot):
        try:
            print('REMOVING1', self.import_path_rerun_filename)
            os.remove(self.import_path_rerun_filename)
        except:
            pass
        self.handle_response(self.output_path, self.run_model_thread.code, self.run_model_thread.explanation, isPlot)
        self.scroll_area.verticalScrollBar().setValue(self.scroll_area.verticalScrollBar().maximum())
        print('result handled.')


    def handle_suggestions(self):
        try:
            suggestions = ast.literal_eval(self.suggestions)
            suggestions = [n.strip() for n in suggestions]
            isSuggestion_success = True
            print("suggestion success")
        except:
            suggestions = ['Remove all missing values.',
            'Create a graph to hep me better understand my data.',
            'Group my data together and calculate summary statistics.'] 
            print('SUggestion FAILED')
            print(suggestions)
        if not isSuggestion_success:
            print("Default suggestions")
            suggestions = ['Select all sales between Jan 01 and March 31 that have an expected revenue between $10,000 and 25,000.',
                        'Which product type has the highest average cost?',
                        'Remove all dashes from the values in column Product Code.']                                         
        self.display_data_preview(self.data1)                
        self.ai_response("\nNice Data! Here are some ideas of what to do next.") 
        self.display_suggestion_buttons(suggestions)                                                 


    def psudo_type(self, text, font_color='#ffcc66'):
        self.text = text
        print(self.text)
        self.index = 0
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_text)
        self.timer.start(30)
        isLabel = False
        self.label = QLabel("")
        self.label.setAlignment(Qt.AlignmentFlag.AlignLeft)
        self.label.setStyleSheet(f"color:{font_color}; background-color: #1a1a1a; padding: 5px; border-radius: 25px;font: 16px 'Ubuntu';")
        self.label.setWordWrap(True)
        size_policy = QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        self.label.setSizePolicy(size_policy)
        self.label.setMaximumWidth(int((int(self.screen.width() * SCREENWIDTH)) * .45))
        #self.label.setMaximumWidth(100)
        self.label.setFixedHeight(50)
        #self.label.setFixedHeight(self.label.sizeHint().height())
        #self.chat_layout.addStretch()  # add some space at the top
        self.chat_layout.addWidget(self.label)
        #self.chat_layout.addStretch()
        

    # update text for psudo typing
    def update_text(self):
        if not self.text:
            return
        current_char = self.text[self.index]
        self.label.setText(self.label.text() + current_char)
        self.label.setFixedHeight(self.label.sizeHint().height())
        self.scroll_area.verticalScrollBar().setValue(self.scroll_area.verticalScrollBar().maximum())

        # increment index
        self.index += 1

        # stop after text has been fully displayed
        if self.index >= len(self.text):
            self.timer.stop()


    def mousePressEvent(self, event):
        # Detect if the file drop area is clicked
        if self.file_drop_area.underMouse():
            self.open_file_dialog()            


    def dragEnterEvent(self, event):
        # Accept drag event if it contains files
        if event.mimeData().hasUrls():
            event.acceptProposedAction()


    def dropEvent(self, event):
        # Handle file drop
        files = [url.toLocalFile() for url in event.mimeData().urls()]
        if files:
            self.handle_file_upload(files[0])


    def open_file_dialog(self):
        # Open file dialog for selecting a file
        file_dialog = QFileDialog(self)
        file_dialog.setFileMode(QFileDialog.FileMode.ExistingFile)
        if file_dialog.exec():
            file_path = file_dialog.selectedFiles()[0]
            self.handle_file_upload(file_path)


    def read_file(self, filepath):
        if '.xl' in filepath:
            try:
                return pd.read_excel(filepath) 
            except Exception as e:
                return pd.read_excel(filepath, encoding='windows-1252')
        elif '.csv' in filepath:
            try:
                return pd.read_csv(filepath)
            except:
                return pd.read_csv(filepath, encoding='windows-1252')
        elif '.txt' in filepath:
            with open(filepath, 'r', newline='') as f:
                sample = f.read(1024)
                f.seek(0)
                sniffer = csv.Sniffer()
                dialect = sniffer.sniff(sample)
            return pd.read_csv(filepath, dialect=dialect) 
        else:
            raise RuntimeError("Unsuported file type. Supported file types are Excel, csv, and txt files.")
        

    def create_tiny_series(self, df, col):
        df = pd.Series(df[col].unique()).head()
        return df


    def date_format_guesser(self, df_tiny):
        for val in df_tiny.values.tolist():
            guessed_format = guess_datetime_format(str(val))
            if guessed_format is not None:
                return guessed_format
        return None


    def update_date_column_types(self, df, col):
        #try:
        df_tiny = self.create_tiny_series(df, col)
        try:
            df[col+'_t'] = df_tiny.apply(self.is_date)
        except:
            pass
        try:
            if df[col+'_t'].any():
                guessed_format = None # ~!
                #guessed_format = self.date_format_guesser(df_tiny) # ! removed because downgraded to pandas version equal to llama3.2 date
                if guessed_format is not None:
                    try:
                        df[col] = pd.to_datetime(df[col], format=guessed_format)
                    except:
                        print('Failed to convert to datetime')
                else:
                    print("unable to guess format")
                    #df[col] = pd.to_datetime(df[col], errors='ignore')
                #df.drop(col+'_t', axis=1, inplace=True)
            df.drop(col+'_t', axis=1, inplace=True)        
        except:
            pass
        return df


    def is_date(self, val):
        #param fuzzy: bool, ignore unknown tokens in string if True
        try: 
            parse(str(val), fuzzy=False)
            return True

        except ValueError:
            return False


    def num_len(self, val):
        if len(str(val)) > 0:
            return True
        else:
            return False


    def shorten_num_cols(self, df):
        num_cols = df.select_dtypes(include=['int64', 'float64'])
        for num_col in num_cols:
            p = df[num_col].apply(self.num_len).any()
            if p:
                df[num_col] = 1
        return df    
    

    def calc_tokens(self, data):
        # to string truncates values > 50 
        # changed from to string to markdown
        x = int(len(data.to_markdown()) / 1.5) #llama3.2 (ollama) says hugging face says 1.5
        return x
    

    def replace_col_vals_unique(self, df):
        num_rows = df.shape[0]
        for col in df.columns:
            if df[col].dtype == object:
                ul = df[col].unique().tolist()
                if len(ul) < num_rows:
                    while len(ul) < num_rows:
                        ul.append(ul[randrange(len(ul))])
                else:
                    ul = ul[:num_rows]
                df[col] = ul
        return df


    # 1 token ~=  4 chars
    # https://help.openai.com/en/articles/4936856-what-are-tokens-and-how-to-count-them
    # llama3.2:1b says that each word is 2 characters
    def trunc_data(self, data, max_col, max_col_u):
        print("MAX COL", max_col, max_col_u)
        if max_col is not None:
            df = self.replace_col_vals_unique(data)
            df = df.head(data[max_col].nunique(dropna=False)) # changed this from head(max_col_U because depending on dataset it is one off for unknown reason            
            df[max_col] = data[max_col].unique()            
        else:
            df = data
        my_context_size = 2000
        # llama3.2:1b = context limit is 500 - 750 words
        # system prompts are ~800 characters
        # llama3.2:1b words are 2 chars long3
        # 800 characters is 400 words of 750 limit
        # my_context_size needs to be 300
        #my_context_size = 500
        orig_len = self.calc_tokens(df)
        print('originallength')
        print(orig_len)
        if orig_len < my_context_size:
            print("less than 3000")
            return df
        else:
            cut_x = 10000
            curr_len = orig_len
            while curr_len > my_context_size:
                if cut_x < 1:
                    print("cut forced to 1")
                    return df.head(1)
                print("Curr", curr_len, cut_x)
                df = df.head(cut_x)
                curr_len = self.calc_tokens(df)
                if curr_len < my_context_size:
                    print('returning', curr_len)
                    print('numrows:',cut_x)
                    print('numtokens', int(len(df.to_string()) / 4))
                    print('num characters', int(len(df.to_string())))
                    return df
                else:
                    if cut_x > 1000:
                        cut_x -= 1000
                    elif cut_x > 101:
                        cut_x -= 100
                    elif cut_x > 11:
                        cut_x -= 10
                    else:
                        cut_x -= 1


    def minimize_embedded_df(self, df):
        max_col_u = 0
        max_col = None
        df = df.head(1000)
        # if type is not str or num check if its date
        print(df.dtypes)
        for col in df.columns:
            if df[col].dtype == object:
                df = self.update_date_column_types(df, col)
                if df[col].dtype == object:
                    cu = df[col].nunique()
                    #print('UNIQUENESS', col, cu)
                    #print('num vals', df.shape[0])
                    #print('cuni', len(df[col].values.tolist()))
                    #print('pcnt unqieuns', (cu / df.shape[0]))
                    if cu > max_col_u and (cu / df.shape[0]) < 0.95:
                        max_col_u = cu
                        max_col = col
        df = self.shorten_num_cols(df)
        df = self.trunc_data(df, max_col, max_col_u)
        return df


    def tiny_markdown_df(self, df):
        df = df.iloc[:, :7]
        df  = df.head(1).to_markdown()
        return df


    def verify_is_column_headers(self):
        df_header_only = pd.read_csv(self.data1_filepath, nrows=0)
        headers = df_header_only.columns.tolist()
        is_column_headers = model.is_column_headers(self.llm, headers)
        if 'no' in is_column_headers.lower():
            raise RuntimeError("No column headers detected. This app currently only supports tabular data such as spreadsheets.")


    def handle_file_upload(self, file_path):
            self.file_drop_area.setVisible(False)
            self.input_box.setVisible(True)
            self.submit_button.setVisible(True)
            self.upload_icon.setVisible(True)
            
            file_label = QLabel(f"File uploaded: {file_path}")
            file_label.setStyleSheet("color: #ffffff; background-color: #1a1a1a; padding: 10px; border-radius: 5px;")
            file_label.setFixedHeight(file_label.sizeHint().height())
            file_label.setFixedWidth(file_label.sizeHint().width())
            self.chat_layout.addWidget(file_label, alignment= Qt.AlignmentFlag.AlignRight)
            try:
                timeread = time.time()
                data = self.read_file(file_path)
                self.data1 = data.copy()
                path, filename = os.path.split(file_path)
                self.data1_filepath = os.path.join(self.work_dir, filename)
                self.prev_filepath = self.data1_filepath
                self.data1.to_csv(self.data1_filepath, index=False)
                self.data1_trunc = self.minimize_embedded_df(self.data1)
                self.data1_col = list(self.data1.columns)    
                self.llm = model.build_llm_cpp()
                #self.verify_is_column_headers()
                self.markdown_df = self.data1_trunc.to_markdown()
                self.original_markdown_df = str(self.markdown_df)
                self.tiny_df = self.tiny_markdown_df(self.data1)
                if not self.update_temp_runs():
                    msg = QMessageBox(self)
                    msg.setIcon(QMessageBox.Critical)
                    msg.setWindowTitle("Error")
                    msg.setText("You have exceeded the 10 Free trial uploads. To upgrade your app to the full and unlimited version, please visit AirplaneMode.ai.")
                    msg.setStandardButtons(QMessageBox.Ok)
                    msg.setStyleSheet("""
                        QMessageBox {
                            font-size: 16px;
                            font-family: 'Ubuntu';
                            color: white;
                        }
                        QPushButton {
                            font-size: 14px;
                            color: white;
                        }
                        QMessageBox QLabel {
                            color: white;
                        }
                    """)

                    if msg.exec() == QMessageBox.Ok:
                        pass
                    #    sys.exit(1)
                    #    self.close()
                    #    QApplication.instance().quit()
                else:
                    print("Tiny Markdown")
                    print(self.tiny_df) 
                    self.run_suggestion_with_loader()
            except Exception as e:
                traceback.print_exc()
                # Display an error message if the file could not be read
                error_label = QLabel(f"Could not read file: {e}")
                error_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
                error_label.setStyleSheet("color: #ff0000; padding: 10px; border-radius: 5px;")
                self.chat_layout.addWidget(error_label)


    def newline_suggestion(self, suggestion):
        ns = ''
        char_count = 0
        for c in suggestion:
            if char_count > 100 and c == ' ':
                ns += '\n'
                char_count = 0
            ns += c
            char_count += 1
        return ns
            

    def display_suggestion_buttons(self, suggestions):
        button_layout = QVBoxLayout()
        for suggestion in suggestions:
            suggestion = self.newline_suggestion(suggestion)
            button = QPushButton(suggestion)
            button.setStyleSheet("""
                QPushButton {
                    background-color: #1a1a1a;
                    color: 	#f5f5dc;
                    border: 1px solid #444;
                    border-radius: 6px;
                    padding: 10px;
                    font: 16px 'Ubuntu Mono', monospace;
                }
                QPushButton:hover {
                    background-color: #2d2d2d;
                    border: 1px solid #ffcc66;
                }
            """)
            size_policy = QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
            button.setSizePolicy(size_policy)
            button.setMaximumWidth(int((int(self.screen.width() * SCREENWIDTH))))
            button.setFixedHeight(50)
            button.clicked.connect(lambda _, s=suggestion: self.handle_suggestion_click(s))
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button_layout.addWidget(button)

        #button = QPushButton('More options...')
        #size_policy = QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        #button.setSizePolicy(size_policy)
        #button.setMaximumWidth(int((int(self.screen.width() * SCREENWIDTH))))
        #button.setFixedHeight(40)
        #button.clicked.connect(lambda _, s=suggestion: self.handle_suggestion_click(s))
        #button_layout.addWidget(button)

        #button.setStyleSheet("background-color: #1c1c1c; color: #FFA500; padding: 10px; border-radius: 5px; font:14px;")#dbbb88

        #button_container = QWidget()
        #button_container.setLayout(button_layout)
        #self.chat_layout.addWidget(button_container, alignment=Qt.AlignmentFlag.AlignLeft)
        # Wrap the layout in a QWidget and add to chat layout
        button_container = QWidget()
        button_container.setLayout(button_layout)
        self.chat_layout.addWidget(button_container, alignment=Qt.AlignmentFlag.AlignHCenter)
        print('suggestion scroll')
        QApplication.processEvents()
        QTimer.singleShot(0, self.scroll_to_bottom)  


    def handle_suggestion_click(self, suggestion):
        print("USER SELECTED SUGGESTION:", suggestion)
        user_label = QLabel()
        user_label.setStyleSheet(
            "color: #ffe1ad; background-color: #333333; padding: 5px; border-radius: 5px; font: 16px 'Ubuntu';"
        )
        user_label.setWordWrap(True)
        user_label.setText(f"You: {suggestion}")
        size_policy = QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        user_label.setSizePolicy(size_policy)
        user_label.setMaximumWidth(int((int(self.screen.width() * SCREENWIDTH)) * 1))
        user_label.setFixedHeight(user_label.sizeHint().height())
        self.chat_layout.addWidget(user_label, alignment= Qt.AlignmentFlag.AlignRight)
        self.submit_prompt(suggestion)


    def display_data_preview(self, data):
        # Limit data preview to first 10 rows
        preview_data = data.head(50)
        
        # Create a QTableWidget for displaying the data preview
        table = QTableWidget(preview_data.shape[0], preview_data.shape[1])
        table.setHorizontalHeaderLabels(preview_data.columns)
        table.setVerticalHeaderLabels([str(i) for i in preview_data.index])

        # Set table width to 80% of the window width and align to the left
        table.setFixedWidth(int(self.screen.width() * SCREENWIDTH) - 300)
        table.setFixedHeight(250)
        #table.setStyleSheet("background-color: #444444; color: #ffffff; gridline-color: #555555;")
        table.setStyleSheet("""
/* ==== body ===================================================== */
QTableWidget {
    background-color: #1a1a1a;      /* dark grey background  */
    color:            #ffffff;      /* white text            */
    gridline-color:   #555555;      /* thin grey grid lines  */
    selection-background-color: #666666;   /* optional */
}

/* ==== data cells: restore borders so rows/cols stay separated == */
QTableWidget::item {
    border-bottom: 1px solid #555555;
    border-right:  1px solid #555555;
}

/* ==== column + row headers ===================================== */
QHeaderView::section {
    background-color: #444444;      /* same as body          */
    color:            #ffffff;      /* white text            */
    padding:          2px 4px;      /* keep some spacing     */

    /* draw borders so header cells line up with body gridlines */
    border-left:   1px solid #555555;
    border-right:  1px solid #555555;
    border-bottom: 1px solid #555555;
}

/* ==== tiny top-left corner ===================================== */
QTableCornerButton::section {
    background-color: #444444;
    border-right:  1px solid #555555;
    border-bottom: 1px solid #555555;
}
""")

        # Populate the table with data
        for row in range(preview_data.shape[0]):
            for col in range(preview_data.shape[1]):
                item = QTableWidgetItem(str(preview_data.iat[row, col]))
                table.setItem(row, col, item)

        # Adjust table policies for scrolling and size
        table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)

        # Align the table to the right in the chat layout
        table_container = QHBoxLayout()
        table_container.addWidget(table)
        table_container.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.chat_layout.addLayout(table_container)
    

    def save_csv_to_file(self):
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save CSV File",
            "dataset.csv",
            "CSV Files (*.csv)"
        )

        if not file_path:
            return

        try:
            shutil.copy(os.path.join(self.work_dir, 'doData_Output.csv'), file_path)
            self.psudo_type(f"Result saved to:\n{file_path}")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to save CSV:\n{str(e)}")


    def save_png_to_file(self):
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Image File",
            "table.png",
            "PNG Image (*.png)"
        )

        if not file_path:
            return

        try:
            shutil.copy(os.path.join(self.work_dir, 'doData_output_pic.png'), file_path)
            self.psudo_type(f"Result saved to:\n{file_path}")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to save PNG:\n{str(e)}")


    def display_result_data(self, data):
        # Limit data preview to first 10 rows
        preview_data = data.head(50)
        
        # Create a QTableWidget for displaying the data preview
        table = QTableWidget(preview_data.shape[0], preview_data.shape[1])
        table.setHorizontalHeaderLabels(preview_data.columns)
        table.setVerticalHeaderLabels([str(i) for i in preview_data.index])

        # Set table width to 80% of the window width and align to the left
        table.setFixedWidth(int(self.screen.width() * SCREENWIDTH) - 300)
        table.setFixedHeight(250)
        table.setStyleSheet("""
/* ==== body ===================================================== */
QTableWidget {
    background-color: #1a1a1a;      /* dark grey background  */
    color:            #ffffff;      /* white text            */
    gridline-color:   #555555;      /* thin grey grid lines  */
    selection-background-color: #666666;   /* optional */
}

/* ==== data cells: restore borders so rows/cols stay separated == */
QTableWidget::item {
    border-bottom: 1px solid #555555;
    border-right:  1px solid #555555;
}

/* ==== column + row headers ===================================== */
QHeaderView::section {
    background-color: #444444;      /* same as body          */
    color:            #ffffff;      /* white text            */
    padding:          2px 4px;      /* keep some spacing     */

    /* draw borders so header cells line up with body gridlines */
    border-left:   1px solid #555555;
    border-right:  1px solid #555555;
    border-bottom: 1px solid #555555;
}

/* ==== tiny top-left corner ===================================== */
QTableCornerButton::section {
    background-color: #444444;
    border-right:  1px solid #555555;
    border-bottom: 1px solid #555555;
}
""")

        # Populate the table with data
        for row in range(preview_data.shape[0]):
            for col in range(preview_data.shape[1]):
                item = QTableWidgetItem(str(preview_data.iat[row, col]))
                table.setItem(row, col, item)

        # Adjust table policies for scrolling and size
        table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)


        # Save result
        download_button = QPushButton()
        download_button.setStyleSheet("""
            QPushButton {
                background-color: #1a1a1a;
                color: #f0e5cf;  /* warm off-white */
                font: 14px 'Ubuntu Mono', monospace;
                border: 1px solid #444;
                border-radius: 4px;
                padding: 4px 10px;
            }
            QPushButton:hover {
                background-color: #2d2d2d;
                color: #ffcc66;
                border: 1px solid #ffcc66;
            }
            QPushButton:pressed {
                background-color: #444;
                color: #ffffff;
                border: 1px solid #888;
            }
        """)
        download_button.setText('Save')
        download_button.setToolTip("Save dataset")
        download_button.clicked.connect(self.save_csv_to_file)


        # Layout for the table and download button
        table_layout = QVBoxLayout()
        table_layout.addWidget(table)
        table_layout.addWidget(download_button, alignment=Qt.AlignmentFlag.AlignRight)


        # Align the table to the left in the chat layout
        table_container = QHBoxLayout()
        table_container.addLayout(table_layout)
        table_container.setAlignment(Qt.AlignmentFlag.AlignLeft)
        self.chat_layout.addLayout(table_container)
    

    def download_table(self, data):
        try:
            # Get the path to the user's Downloads folder
            downloads_folder = os.path.join(os.path.expanduser("~"), "Downloads")
            file_name = "exported_table.csv"  # Default file name

            # Save the table data to the CSV file in the Downloads folder
            data.to_csv(file_name, index=False)
            self.ai_response(f"Table successfully saved to {file_name}!")
        except Exception as e:
            self.ai_response(f"Error saving table: {e}")


    def upload_additional_file(self):
        print('workdir uploadadditional', self.work_dir)
        for filename in os.listdir(self.work_dir):
                file_path = os.path.join(self.work_dir, filename)
                print('deleting', file_path)
                if os.path.isfile(file_path):
                    print('deleted.')
                    os.remove(file_path)
        self.message_history = [{
          "role": "system",
          "content": self.system_prompt

        }]
        self.open_file_dialog()


    def handle_submit(self):
        try:
            user_input = self.input_box.toPlainText()
            if user_input.strip():
                user_label = QLabel()
                user_label.setStyleSheet(
                    "color: #ffe1ad; background-color: #333333; padding: 5px; border-radius: 5px; font: 16px 'Ubuntu';"
                )
                user_label.setWordWrap(True)
                user_label.setText(f"You: {user_input}")
                size_policy = QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
                user_label.setSizePolicy(size_policy)
                user_label.setMaximumWidth(int((int(self.screen.width() * SCREENWIDTH)) * 1))
                user_label.setFixedHeight(user_label.sizeHint().height())
                self.chat_layout.addWidget(user_label, alignment= Qt.AlignmentFlag.AlignRight)
                self.input_box.clear()
                self.submit_prompt(user_input)
        except:
            traceback.print_exc()


    def submit_prompt(self, user_input):
        print('user says:', user_input)
        import_path = self.data1_filepath                    
        self.output_path = os.path.join(self.work_dir, 'doData_Output.csv')
        if os.path.exists(self.output_path):
            print("Howtput exists")
            df_rerun = pd.read_csv(self.output_path , nrows=0)
            df_original = pd.read_csv(self.data1_filepath, nrows=0)
            rerun_headers = df_rerun.columns.tolist()
            original_headers = df_original.columns.tolist()
            print('rerunheaders:', rerun_headers)
            is_current_dataset = model.is_prompt_for_current_dataset(user_input, self.llm, rerun_headers, original_headers)
            print('is it current?')
            if 'yes' in is_current_dataset.lower():
                print('yes it is')
                self.import_path_rerun_filename = os.path.join(self.work_dir, 'doData_Output_rerun.csv')
                os.rename(self.output_path, self.import_path_rerun_filename)
                import_path = self.import_path_rerun_filename
            else:
                print('no its not')
                import_path = self.data1_filepath
                self.markdown_df = self.original_markdown_df 
                print('original import path:', import_path)
                print('original markdown')
                print(self.markdown_df)
        print('Inputpath:', import_path)
        print('Outputpath:', self.output_path)
        print('previouslyon:', self.prev_filepath)
        self.model_input = {"import_file":import_path, "user_input":user_input, "output_path": self.output_path, "prev_path": self.prev_filepath}
        self.prev_df_markdown = self.markdown_df
        self.old_message_history = self.message_history      
        self.run_model_with_loader()


    def display_png_in_chat_layout(self, image_path):
        image_label = QLabel()
        pixmap = QPixmap(image_path)

        if pixmap.isNull():
            print(f"Failed to load image: {image_path}")
            return

        # Optionally scale the image to fit max width
        max_width = int((int(self.screen.width() * SCREENWIDTH)) * 0.45)
        if pixmap.width() > max_width:
            pixmap = pixmap.scaledToWidth(max_width, Qt.SmoothTransformation)

        image_label.setPixmap(pixmap)
        image_label.setAlignment(Qt.AlignLeft)
        image_label.setStyleSheet("padding: 5px; background-color: #1a1a1a; border-radius: 5px;")

        size_policy = QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        image_label.setSizePolicy(size_policy)

        # Save button
        download_button = QPushButton()
        download_button.setStyleSheet("""
            QPushButton {
                background-color: #1a1a1a;
                color: #f0e5cf;
                font: 14px 'Ubuntu Mono', monospace;
                border: 1px solid #444;
                border-radius: 4px;
                padding: 4px 10px;
            }
            QPushButton:hover {
                background-color: #2d2d2d;
                color: #ffcc66;
                border: 1px solid #ffcc66;
            }
            QPushButton:pressed {
                background-color: #444;
                color: #ffffff;
                border: 1px solid #888;
            }
        """)
        download_button.setText('Save')
        download_button.setToolTip("Save Image")
        download_button.clicked.connect(self.save_png_to_file)

        # Row layout to align button to the right below image
        button_row = QHBoxLayout()
        button_row.addStretch()
        button_row.addWidget(download_button)

        # Vertical layout: image on top, button underneath right-aligned
        image_layout = QVBoxLayout()
        image_layout.addWidget(image_label)
        image_layout.addLayout(button_row)

        # Wrap in a QWidget to contain layout properly
        container = QWidget()
        container.setLayout(image_layout)

        # Add to chat layout (left-aligned)
        self.chat_layout.addWidget(container, alignment=Qt.AlignmentFlag.AlignLeft)



    def ai_response(self, ai_response, font_color='#ffcc66', font_size='16px'):
        try:
            ai_label = QLabel(ai_response)
            ai_label.setAlignment(Qt.AlignmentFlag.AlignLeft) ##EA97FF
            ai_label.setStyleSheet(f"color: {font_color}; background-color: #1a1a1a; padding: 5px; border-radius: 5px;font: {font_size} 'Ubuntu';")                                    
            ai_label.setWordWrap(True)  # Enable word wrapping
            size_policy = QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
            ai_label.setSizePolicy(size_policy)
            ai_label.setMaximumWidth(int((int(self.screen.width() * SCREENWIDTH)) * .45))
            ai_label.setFixedHeight(ai_label.sizeHint().height())
            self.chat_layout.addWidget(ai_label)
        except:
            print('Failed to print.')

    
    def handle_response(self, output_path, code, explanation, isPlot):
        try:
            print("RESULT PATH")
            print(output_path)
            try:
                self.data1_result = pd.read_csv(output_path, on_bad_lines='skip')                
            except:
                self.data1_result = self.data1
            if isPlot:
                self.display_png_in_chat_layout(os.path.join(self.work_dir, 'doData_output_pic.png'))
            else:
                self.display_result_data(self.data1_result)
            #self.message_history = model.update_messages(self.message_history, 'user', self.system_prompt) # wtf is this
            self.scroll_area.verticalScrollBar().setValue(self.scroll_area.verticalScrollBar().maximum()) 
            QApplication.processEvents()
            QTimer.singleShot(0, self.scroll_to_bottom)   
            self.psudo_type(explanation)  
        except Exception as e:
            print("ERROR IN GUI - Rs")
            exc_type, exc_obj, exc_tb = sys.exc_info()
            traceback.print_exc()


    def authenticate_app(self):
        encoded_password = BIG_SECRET_PASSWORD.encode()
        cipher = Fernet(encoded_password)
        self.token_dir = os.path.join(self.get_base_dir(), 'user')
        with open(os.path.join(self.token_dir, 'nse.txt'), 'r') as f:
            n = f.read()
            print("n:", n)
        name = cipher.decrypt(n)
        print('nameLL', name)
        with open(os.path.join(self.token_dir, 'fse.txt'), 'r') as f:
            p = f.read()
            print('p:', p.read())
        fingerprint = cipher.decrypt(p)
        print("finger", fingerprint)


    def read_auth_token(self):
        self.token_dir = os.path.join(self.get_base_dir(), 'user')
        auth_code = os.path.join(self.token_dir, 'auth.txt')
        auth_code_path = Path(auth_code)
        with open(auth_code_path, 'r') as f:
            user_code = f.read().strip()
        user_code_bytes = user_code.encode()
        return user_code_bytes
    

    def write_auth_token(self, new_auth_token):
        self.token_dir = os.path.join(self.get_base_dir(), 'user')
        auth_code = os.path.join(self.token_dir, 'auth.txt')
        auth_code_path = Path(auth_code)
        print('new auth token', new_auth_token)
        with open(auth_code_path, 'w+') as f:
            f.write(new_auth_token.decode())        


    def validate_user(self):  
        try:      
            user_code_bytes = self.read_auth_token()
            is_full, num_runs = self.parse_usercode(user_code_bytes)
            return is_full, num_runs
        except:
            RuntimeError("Could not authenticate user. Application files have been corrupted. Please re-install app or visit AirplaneMode.ai for help.")    


    def parse_usercode(self, usercode):
        encoded_password = BIG_SECRET_PASSWORD.encode()
        cipher = Fernet(encoded_password)
        decoded_usercode = cipher.decrypt(usercode)
        decoded_usercode = decoded_usercode.decode()
        print('dsoo', decoded_usercode)
        is_full, num_runs = decoded_usercode.split('~')
        if 'validated' in is_full:
            return True, -1
        else:
            print("numruns:", num_runs)
            return False, int(num_runs)


    def validate_upgrade_token(self, usercode):
        is_valid = self.parse_usercode(usercode)
        if is_valid:
            self.write_auth_token(usercode.encode())
            return True
        else:
            return False

    
    def update_user_auth(self, num_runs):
        encoded_password = BIG_SECRET_PASSWORD.encode()
        cipher = Fernet(encoded_password)
        s = 'temp~' + str(num_runs)
        result = cipher.encrypt(s.encode())
        self.write_auth_token(result)
   

    def update_temp_runs(self):
        encoded_password = BIG_SECRET_PASSWORD.encode()
        cipher = Fernet(encoded_password)
        user_code_bytes = self.read_auth_token()
        is_full, num_runs = self.parse_usercode(user_code_bytes)
        print("ISFUKKL", is_full)
        if is_full:
            result = "validated~-1"
            print("isfull result:", result)
            same_result = cipher.encrypt(result.encode())
            self.write_auth_token(same_result)
            return True
        else:
            num_runs = int(num_runs)
            print("remaining nuimbruns", num_runs)
            num_runs -= 1
            print('nowrun:', num_runs)
            self.update_banner(num_runs)
            if num_runs < 0:
                return False
            else:
                self.update_user_auth(num_runs)
                return True
    

    def update_banner(self, num_runs):
        if num_runs < 0:
            num_runs = 1
        self.banner_label.setText("Free trial – " + str(num_runs) + " file uploads remaining")
        self.banner_label.repaint() 


    def read_fp_token(self, token_num):
        self.token_dir = os.path.join(self.get_base_dir(), 'user')
        fp = os.path.join(self.token_dir, 'auth' + str(token_num) + '.txt')
        auth_code_path = Path(fp)
        with open(auth_code_path, 'r') as f:
            fp = f.read().strip()
        fp_bytes = fp.encode()
        return fp_bytes


    def write_fp_token(self, token, fp_num):
        self.token_dir = os.path.join(self.get_base_dir(), 'user')
        fp_code = os.path.join(self.token_dir, 'auth' + str(fp_num) + '.txt')
        print('code_p', fp_code)
        fp_code_path = Path(fp_code)
        print('code_path', fp_code_path)
        with open(fp_code_path, 'w+') as f:
            f.write(token.decode())   


    def validate_fg(self):
        encoded_password = BIG_SECRET_PASSWORD.encode()
        cipher = Fernet(encoded_password)
        fp_bytes1 = self.read_fp_token(1)
        fp1_decrypt = cipher.decrypt(fp_bytes1).decode()
        print('fp1:', fp1_decrypt)
        fp = self.generate_computer_fingerprint()
        print('fingerprint()', fp)
        if fp1_decrypt == 'new':
            print('new fp')
            fp_enc = cipher.encrypt(fp.encode())
            print('fp_enc:', fp_enc)
            self.write_fp_token(fp_enc, 1)
            fp2_enc = cipher.encrypt(fp.encode())
            print('fp_enc2:', fp2_enc)
            self.write_fp_token(fp2_enc, 2)
            return True
        else:
            fp_bytes2 = self.read_fp_token(2)
            fp2_decrypt = cipher.decrypt(fp_bytes2).decode()
            print('fp2:', fp2_decrypt)
            if fp1_decrypt == fp2_decrypt:
                return True
            else:
                return False
            


    def generate_computer_fingerprint(self):
        components = [
            platform.node(),             # Hostname
            platform.system(),           # OS name
            platform.machine(),          # Machine type
            platform.processor(),        # CPU type
            str(uuid.getnode()),         # MAC address
        ]
        combined = '|'.join(components)
        #fingerprint = hashlib.sha256(combined.encode()).hexdigest()
        return combined
    

def check_machine_competence():
    if multiprocessing.cpu_count() < 16:
        return False
    else:
        return True
    
    
def resource_path(relative_path):
    try:
        base_path = sys._MEIPASS
        print('t-dir', base_path)
    except Exception:
        base_path = os.path.abspath(".")
        print('exceptdtem dir')
        print(base_path)
    return os.path.join(base_path, relative_path)






if __name__ == "__main__": 
    app = QApplication(sys.argv)
    

    
    icon_path = resource_path("images/logo.ico")   # use .png on mac/linux if you prefer
    icon = QIcon(icon_path)

    # Diagnostic prints you can delete later
    print("Icon exists:", os.path.exists(icon_path))     # should say True
    print("icon null?:", icon.isNull())                  # should say False

    app.setWindowIcon(icon)            # app-wide default icon

    chat_interface = ChatInterface(icon)
   
    
    chat_interface.show()
    print("icon null on window?", chat_interface.windowIcon().isNull())
    sys.exit(app.exec())

