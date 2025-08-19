import cv2 as cv


class MOD:
    def __init__(self, vid_path: str, min_contour_area: int = 75, rectangle_thickness: int = 1,
                 font_scale: float = 0.35,
                 font_thickness: int = 1, label: str = 'Item') -> None:
        self.vid_path = vid_path

        self.min_contour_area = min_contour_area

        self.rectangle_thickness = rectangle_thickness

        self.font_scale = font_scale
        self.font_thickness = font_thickness

        self.label = label

    def analyze_motion(self) -> None:

        back_sub = cv.createBackgroundSubtractorMOG2()

        vid = cv.VideoCapture(self.vid_path)

        if not vid.isOpened():
            exit()

        width = int(vid.get(cv.CAP_PROP_FRAME_WIDTH))
        height = int(vid.get(cv.CAP_PROP_FRAME_HEIGHT))
        fps = vid.get(cv.CAP_PROP_FPS)

        fourcc = cv.VideoWriter_fourcc(*'mp4v')
        out = cv.VideoWriter("output.mp4", fourcc, fps, (width, height))

        while vid.isOpened():

            ret, frame = vid.read()

            if not ret:
                break

            fg_mask = back_sub.apply(frame)

            kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3))
            mask_eroded = cv.morphologyEx(fg_mask, cv.MORPH_ERODE, kernel)

            contours, _ = cv.findContours(mask_eroded, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
            largest_contours = [cnt for cnt in contours if cv.contourArea(cnt) > self.min_contour_area]

            frame_out = frame.copy()

            for num, cnt in enumerate(largest_contours):
                x, y, w, h = cv.boundingRect(cnt)

                label = f"{self.label} {num + 1}"

                frame_out = cv.putText(frame_out, label, (x, y - 10), cv.FONT_HERSHEY_SIMPLEX, self.font_scale,
                                       (255, 255, 255),
                                       self.font_thickness, cv.LINE_AA)
                frame_out = cv.rectangle(frame_out, (x, y), (x + w, y + h), (255, 255, 255), self.rectangle_thickness)

            out.write(frame_out)

        vid.release()
        out.release()


if __name__ == '__main__':
    mod = MOD('preview.mp4')
    mod.analyze_motion()
