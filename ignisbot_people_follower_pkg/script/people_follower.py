#!/usr/bin/env python3

# ROS imports
import rospy

# OpenPose objects
from openpose_ros_msgs.msg import PersonDetection, BodypartDetection

class IgnisPoepleFollower(object):

    def __init__(self):
        self.not_found_counter = 0
        self.found_counter = 0
        # Times you need to detect a person or not detect to change state
        self.delta_counter = 5

        self.common_rate = rospy.Rate(5)
        self.global_detection_topic = '/ignis_peopletracker_ros/global_detection'
        self._check_global_detection_ready()
        rospy.Subscriber(self.global_detection_topic, BodypartDetection, self.global_persondetection_callback)

    
    def _check_global_detection_ready(self):
        self.global_detection = None
        self.person_found = False
        rospy.logdebug("Waiting for "+self.global_detection_topic+" to be READY...")
        while self.global_detection is None and not rospy.is_shutdown():
            try:
                self.global_detection = rospy.wait_for_message(self.global_detection_topic, BodypartDetection, timeout=1.0)
                rospy.logdebug("Current "+self.global_detection_topic+" READY=>")

            except:
                rospy.logerr("Current "+self.global_detection_topic+" not ready yet, retrying...")
        
        self.person_found = self.check_person_found(self.global_detection)
    
    def check_person_found(self, bodypart_msg):

        if bodypart_msg.x != 0 or bodypart_msg.y != 0:
            if self.not_found_counter > 0:
                self.not_found_counter -= 1            
            self.found_counter += 1
            # To avoid value getting too big
            if self.found_counter > self.delta_counter:
                self.found_counter = self.delta_counter 
        else:            
            self.not_found_counter += 1
            # To avoid value getting too big
            if self.not_found_counter > self.delta_counter:
                self.not_found_counter = self.delta_counter 

            if self.found_counter > 0:
                self.found_counter -= 1
        
        if self.found_counter >= self.delta_counter:
            self.not_found_counter = 0
            self.person_found = True
            rospy.logwarn("Person FOUND!")
        elif self.not_found_counter >= self.delta_counter:
            self.found_counter = 0
            self.person_found = False
            rospy.logwarn("PersonLost")
        else:
            rospy.logwarn("No Person change")
       

    def global_persondetection_callback(self, msg):
        """
        This call back processes theglobal person detection.
        This is a mean of all the body parts detection of all the people detected.
        Its the person detection equivalent to blobs.
        """
        self.global_detection = msg        
        self.check_person_found(self.global_detection)
        

    def person_search(self):
        rospy.logwarn("Starting PersonSearch...")

        #while not self.person_found and not rospy.is_shutdown():
        while not rospy.is_shutdown():
            self.common_rate.sleep()
        
        rospy.logwarn("PersonSearch finished. PersonFound")




if __name__ == "__main__":
    rospy.init_node("peoplet_follower_test_node", log_level=rospy.DEBUG)
    pf_object = IgnisPoepleFollower()
    pf_object.person_search()
