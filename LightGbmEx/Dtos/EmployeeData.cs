using System;
using System.Collections.Generic;
using System.Text;
using Microsoft.ML.Data;
namespace LightGbmEx.Dtos
{
    public class EmployeeData
    {
        [LoadColumn(0)]
        public float Experience { get; set; }
        
        [LoadColumn(1)]
        public float SkillScore { get; set; }
        
        [LoadColumn(2)]
        public float CertificationCount { get; set; }
        
        [LoadColumn(3)]
        public float CommunicationScore { get; set; }
        
        [LoadColumn(4)]
        public float ProjectsCompleted
        { get; set; }

        [LoadColumn(5)]
        public float Salary { get; set; }
    }
}
