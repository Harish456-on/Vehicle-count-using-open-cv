# Vehicle center point
            cx = int(x + w/2)
            cy = int(y + h/2)
            cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)