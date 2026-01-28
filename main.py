import time
import random
import pyautogui
import cv2
import numpy as np
import keyboard
import threading
import logging
import os
import sys
import playsound
from typing import Optional, Tuple

BANNER = r"""
   ___  __  ____________     ___  _________________  ______
  / _ |/ / / /_  __/ __ \   / _ |/ ___/ ___/ __/ _ \/_  __/
 / __ / /_/ / / / / /_/ /  / __ / /__/ /__/ _// ___/ / /   
/_/ |_\____/ /_/  \____/  /_/ |_\___/\___/___/_/    /_/    
                                        л    By Vados2343 v1 
  ____________ 
 / ___/ __/_  |
/ /___\ \/ __/ 
\___/___/____/ 
"""

SOUNDS = {
    "activate": ["waitinghere01", "waitinghere02", "waitinghere03", "waitinghere04"],
    "accept": ["affirmative01", "affirmative02", "affirmative03"],
    "deactivate": ["deac"],
    "eror": ["eror", "eror1"],
    "startup": ["up", "up1", "up2"],
    "cancel": ["suit_denydevice"],
    "success": ["match_started", "match_started1", "suc1", "suc2"]
}

def play_random_sound(action: str):
    try:
        cdir = os.path.dirname(os.path.abspath(sys.argv[0]))
        sound_name = random.choice(SOUNDS[action])
        soundfilepath = os.path.join(cdir, "sounds", f"{sound_name}.wav")
        if not os.path.exists(soundfilepath):
            logging.warning(f"Sound file '{soundfilepath}' not found.")
            return
        playsound.playsound(soundfilepath)
    except KeyError:
        logging.warning(f"Action '{action}' not defined in SOUNDS dictionary.")
    except Exception as e:
        logging.error(f"Error playing sound for action '{action}': {e}")

class AcceptButtonClicker:
    def __init__(self):
        self.active = False
        self.accept_thread: Optional[threading.Thread] = None
        self.template_path = "accept.png"
        self.template = self.load_template()
        self.lock = threading.Lock()
        self.cached_coords = None
        self.stop_event = threading.Event()
        self.screen_width, self.screen_height = pyautogui.size()
        self.screen_region = self.calculate_screen_region()
        self.hsv_lower = np.array([35, 150, 150], dtype=np.uint8)
        self.hsv_upper = np.array([85, 255, 255], dtype=np.uint8)
        self.template_scale_range = (0.8, 1.2)
        self.template_scale_steps = 10
        self.template_threshold = 0.6
        self.min_target_size = (100, 50)
        self.max_target_size = (500, 200)
        self.red_button_hsv_ranges = [
            (np.array([0, 150, 150], dtype=np.uint8), np.array([10, 255, 255], dtype=np.uint8)),
            (np.array([170, 150, 150], dtype=np.uint8), np.array([179, 255, 255], dtype=np.uint8))
        ]
        self.red_button_size = (50, 50, 500, 500)

    def calculate_screen_region(self) -> Tuple[int, int, int, int]:
        width = 600
        height = 400
        left = (self.screen_width - width) // 2
        top = (self.screen_height - height) // 2
        return (left, top, width, height)

    def load_template(self) -> Optional[np.ndarray]:
        if not os.path.exists(self.template_path):
            logging.warning(f"Template image '{self.template_path}' not found.")
            return None
        template = cv2.imread(self.template_path, cv2.IMREAD_COLOR)
        if template is None:
            logging.error(f"Failed to load template image '{self.template_path}'.")
        return template

    def find_and_click_accept(self) -> bool:
        try:
            img, left, top = self.capture_screen()
            if img is None:
                return False
            if self.cached_coords:
                adjusted_x, adjusted_y = self.cached_coords
                if self.is_button_at_position(img, adjusted_x - left, adjusted_y - top):
                    self.click_at(adjusted_x, adjusted_y)
                    logging.info(f"Clicked 'Accept' button at cached coordinates ({adjusted_x}, {adjusted_y}).")
                    return True
                else:
                    self.cached_coords = None
            if self.find_and_click_accept_with_template(img, left, top):
                return True
            return self.find_and_click_accept_with_mask(img, left, top)
        except Exception as e:
            logging.error(f"Unexpected error in find_and_click_accept: {e}")
            play_random_sound('eror')
            return False

    def is_button_at_position(self, img: np.ndarray, x: int, y: int) -> bool:
        try:
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            pixel = hsv[int(y), int(x)]
            return all(self.hsv_lower <= pixel) and all(pixel <= self.hsv_upper)
        except IndexError:
            return False
        except Exception as e:
            logging.error(f"Error in is_button_at_position: {e}")
            return False

    def find_and_click_accept_with_template(self, img: np.ndarray, left: int, top: int) -> bool:
        try:
            if self.template is None:
                return False
            gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            gray_template = cv2.cvtColor(self.template, cv2.COLOR_BGR2GRAY)
            best_match = None
            best_val = self.template_threshold
            for scale in np.linspace(self.template_scale_range[0], self.template_scale_range[1], self.template_scale_steps)[::-1]:
                resized_template = cv2.resize(gray_template, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
                if resized_template.shape[0] > gray_img.shape[0] or resized_template.shape[1] > gray_img.shape[1]:
                    continue
                result = cv2.matchTemplate(gray_img, resized_template, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, max_loc = cv2.minMaxLoc(result)
                if max_val > best_val:
                    best_val = max_val
                    best_match = (max_loc, resized_template.shape[1], resized_template.shape[0])
            if best_match:
                max_loc, w, h = best_match
                center_x = max_loc[0] + w // 2
                center_y = max_loc[1] + h // 2
                adjusted_x = left + center_x
                adjusted_y = top + center_y
                self.click_at(adjusted_x, adjusted_y)
                self.cached_coords = (adjusted_x, adjusted_y)
                logging.info(f"Clicked 'Accept' button using template at coordinates ({adjusted_x}, {adjusted_y}).")
                return True
            return False
        except Exception as e:
            logging.error(f"Unexpected error in find_and_click_accept_with_template: {e}")
            play_random_sound('eror')
            return False

    def find_and_click_accept_with_mask(self, img: np.ndarray, left: int, top: int) -> bool:
        try:
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            mask = cv2.inRange(hsv, self.hsv_lower, self.hsv_upper)
            kernel = np.ones((3, 3), np.uint8)
            mask = cv2.dilate(mask, kernel, iterations=2)
            mask = cv2.erode(mask, kernel, iterations=1)
            debug_dir = "debug"
            os.makedirs(debug_dir, exist_ok=True)
            cv2.imwrite(os.path.join(debug_dir, "accept_mask.png"), mask)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                x, y, w, h = cv2.boundingRect(cnt)
                if self.min_target_size[0] <= w <= self.max_target_size[0] and self.min_target_size[1] <= h <= self.max_target_size[1]:
                    center_x = x + w // 2
                    center_y = y + h // 2
                    adjusted_x = left + center_x
                    adjusted_y = top + center_y
                    self.click_at(adjusted_x, adjusted_y)
                    self.cached_coords = (adjusted_x, adjusted_y)
                    logging.info(f"Clicked 'Accept' button using color mask at coordinates ({adjusted_x}, {adjusted_y}).")
                    return True
            logging.debug("The 'Accept' button was not found using color masking.")
            return False
        except Exception as e:
            logging.error(f"Unexpected error in find_and_click_accept_with_mask: {e}")
            play_random_sound('eror')
            return False

    def find_red_button(self) -> bool:
        try:
            img, left, top = self.capture_screen()
            if img is None:
                return False
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
            for lower, upper in self.red_button_hsv_ranges:
                mask += cv2.inRange(hsv, lower, upper)
            kernel = np.ones((3, 3), np.uint8)
            mask = cv2.dilate(mask, kernel, iterations=2)
            mask = cv2.erode(mask, kernel, iterations=1)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                x, y, w, h = cv2.boundingRect(cnt)
                if self.red_button_size[0] <= w <= self.red_button_size[2] and self.red_button_size[1] <= h <= self.red_button_size[3]:
                    debug_dir = "debug"
                    os.makedirs(debug_dir, exist_ok=True)
                    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 255), 2)
                    cv2.imwrite(os.path.join(debug_dir, "red_button_detected.png"), img)
                    logging.info(f"Red button detected at coordinates ({x}, {y}, {w}, {h}).")
                    return True
            logging.debug("Red button not found.")
            return False
        except Exception as e:
            logging.error(f"Unexpected error in find_red_button: {e}")
            play_random_sound('eror')
            return False

    def capture_screen(self) -> Tuple[Optional[np.ndarray], int, int]:
        try:
            screenshot = pyautogui.screenshot(region=self.screen_region)
            img = cv2.cvtColor(np.array(screenshot), cv2.COLOR_RGB2BGR)
            left, top = self.screen_region[0], self.screen_region[1]
            return img, left, top
        except Exception as e:
            logging.error(f"Error capturing screen: {e}")
            play_random_sound('eror')
            return None, 0, 0

    def click_at(self, x: int, y: int):
        try:
            pyautogui.moveTo(x, y)
            time.sleep(random.uniform(0.05, 0.15))
            pyautogui.click()
            logging.debug(f"Mouse moved to ({x}, {y}) and clicked.")
        except Exception as e:
            logging.error(f"Error in click_at: {e}")
            play_random_sound('eror')

    def accept_loop(self):
        accept_attempts = 0
        max_accept_attempts = 5
        while not self.stop_event.is_set():
            try:
                wait_time = random.uniform(1, 5)
                logging.info(f"Waiting {wait_time:.2f} seconds before checking for the 'Accept' button.")
                time.sleep(wait_time)
                if self.stop_event.is_set():
                    break
                clicked = self.find_and_click_accept()
                if clicked:
                    accept_attempts += 1
                    play_random_sound('accept')
                    total_time = 0
                    max_total_time = 20
                    red_button_found = False
                    while total_time < max_total_time and not self.stop_event.is_set():
                        check_interval = random.uniform(3, 6)
                        logging.info(f"Waiting {check_interval:.2f} seconds before checking for the red button.")
                        time.sleep(check_interval)
                        total_time += check_interval
                        if self.stop_event.is_set():
                            break
                        red_button_found = self.find_red_button()
                        if red_button_found:
                            logging.info("The match was not accepted by all players. Continuing to search.")
                            play_random_sound('cancel')
                            break
                        else:
                            logging.info("Red button not detected. Continuing to wait.")
                    if not red_button_found and not self.stop_event.is_set():
                        additional_wait = random.uniform(5, 10)
                        logging.info(f"Waiting an additional {additional_wait:.2f} seconds before deactivating the script.")
                        time.sleep(additional_wait)
                        logging.info("Game started successfully. Deactivating the script.")
                        play_random_sound('success')
                        self.deactivate()
                        break
                else:
                    logging.info("The 'Accept' button was not found. Retrying shortly.")
                    time.sleep(2)
                if accept_attempts >= max_accept_attempts:
                    logging.info(f"Reached the maximum number of attempts ({max_accept_attempts}). Deactivating the script.")
                    play_random_sound('deactivate')
                    self.deactivate()
                    break
            except Exception as e:
                logging.error(f"Unexpected error in accept_loop: {e}")
                play_random_sound('eror')
                time.sleep(2)

    def toggle_active(self):
        with self.lock:
            if not self.active:
                self.active = True
                logging.info("Script activated.")
                play_random_sound('activate')
                self.stop_event.clear()
                self.accept_thread = threading.Thread(target=self.accept_loop)
                self.accept_thread.start()
            else:
                logging.info("Script deactivating via toggle.")
                self.deactivate()

    def deactivate(self):
        with self.lock:
            if self.active:
                self.active = False
                self.stop_event.set()
                if self.accept_thread and self.accept_thread.is_alive():
                    if threading.current_thread() != self.accept_thread:
                        self.accept_thread.join()
                    else:
                        logging.debug("Attempted to join current thread; skipping join.")
                logging.info("Script deactivated.")
                play_random_sound('deactivate')
    def on_key_event(self, event):
        if event.name == 'caps lock' and event.event_type == 'down':
            logging.info("Caps Lock нажата.")
            self.toggle_active()

    def run(self):
        print(BANNER)
        logging.info("Script started. Press Caps Lock to activate/deactivate.")
        play_random_sound('startup')
        keyboard.hook(self.on_key_event)
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            logging.info("Script terminated by user.")
            self.deactivate()
        finally:
            keyboard.unhook_all()

def main():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        handlers=[
            logging.FileHandler("accept_clicker.log"),
            logging.StreamHandler()
        ]
    )
    clicker = AcceptButtonClicker()
    clicker.run()

if __name__ == '__main__':
    main()
