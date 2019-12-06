#!/usr/bin/env python3

# ROS imports
import rospy

# OpenPose objects
from openpose_ros_msgs.msg import PersonDetection, BodypartDetection

class IgnisPoepleFollower(object):

    def __init__(self):
        self.common_rate = rospy.Rate(5)
        self.global_detection_topic = '/ignis_peopletracker_ros/global_detection'
        self._check_global_detection_ready()
        rospy.Subscriber(self.global_detection_topic, BodypartDetection, self.global_persondetection_callback)

    
    def _check_global_detection_ready(self):
        self.global_detection = None
        rospy.logdebug("Waiting for "+self.global_detection_topic+" to be READY...")
        while self.global_detection is None and not rospy.is_shutdown():
            try:
                self.global_detection = rospy.wait_for_message(self.global_detection_topic, BodypartDetection, timeout=1.0)
                rospy.logdebug("Current "+self.global_detection_topic+" READY=>")

            except:
                rospy.logerr("Current "+self.global_detection_topic+" not ready yet, retrying...")
        

    def global_persondetection_callback(self, msg):
        """
        This call back processes theglobal person detection.
        This is a mean of all the body parts detection of all the people detected.
        Its the person detection equivalent to blobs.
        """
        self.global_detection = msg        

        if self.global_detection.x != 0 or self.global_detection.y != 0:
            # We have a person detection
            self.person_found = True
        else:
            rospy.logdebug("No person found...")
            self.person_found = False

    def person_search(self):
        rospy.logwarn("Starting PersonSearch...")

        while not self.person_found and not rospy.is_shutdown():
            self.common_rate.sleep()
        
        rospy.logwarn("PersonSearch finished. PersonFound")




if __name__ == "__main__":
    rospy.init_node("peoplet_follower_test_node", log_level=rospy.DEBUG)
    pf_object = IgnisPoepleFollower()
    pf_object.person_search()
