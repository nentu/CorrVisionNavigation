import os
from models.Executer import Executor

script_path = os.path.realpath(__file__)
script_directory = os.path.dirname(script_path)


executor = Executor(script_directory)
