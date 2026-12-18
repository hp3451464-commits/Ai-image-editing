"""python demo.py  (offline)  |  python demo.py --online [image]"""
import sys

from PIL import Image

from editor import apply_plan, save
from parser import EditPlan, Template, TextEdit, parse_command

COMMANDS = [
    "Ek chaha stall cha menu banva: Chaha 15, Coffee 25, Vada Pav 20",
    "Vada Pav chi price 20 chya jagi 25 kar",
    "Background badlun beach lav",
    "Table var ek coffee cup add karo",
    "Vada Pav 30 kar ani background thoda dark ani premium disu de",
]

if "--online" in sys.argv:
    args = [a for a in sys.argv[1:] if a != "--online"]
    image = Image.open(args[0]) if args else None
    for command in COMMANDS:
        print(command, "->", parse_command(command, image).model_dump_json(indent=2))
else:
    menu = apply_plan(EditPlan(action="create_template", template=Template(
        title="Chaha Stall", lines=["Chaha - 15", "Coffee - 25", "Vada Pav - 20"],
        background="#fff8e7", text_color="#3a2414")))
    save(menu, "outputs/menu.png")
    # Third row of the template, in 0-1000 coordinates
    edit = TextEdit(old_text="Vada Pav - 20", new_text="Vada Pav - 25", box_2d=[375, 250, 434, 750])
    save(apply_plan(EditPlan(action="edit", text_edits=[edit]), menu), "outputs/menu_new.png")
    print("OK: outputs/menu.png, outputs/menu_new.png")
